using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.SceneManagement;
using Object = UnityEngine.Object;

namespace ExeudVR.BowlingSim
{
    /// <summary>One pin of the rack. <see cref="Number"/> uses standard 1–10 numbering.</summary>
    public sealed class SimPin
    {
        public int Number;
        public Rigidbody Body;
        /// <summary>The capsule the game's KeepScore tests against the PinSetter (first in children).</summary>
        public CapsuleCollider CountCollider;
        public bool Parked;

        /// <summary>The pin's long axis in world space (local +z, per the rack template rotations).</summary>
        public Vector3 Axis => Body.rotation * Vector3.forward;
    }

    /// <summary>A world-space pose.</summary>
    public struct Pose3
    {
        public Vector3 Position;
        public Quaternion Rotation;
    }

    /// <summary>
    /// What the harness reads from the open scene, once (plan §2.2: scene-bound, not scene-built):
    /// the lane frame, the PinSetter bounds, the rack layout, the prefabs, and every static,
    /// non-trigger collider around the lane (the <c>Lane</c> box, the room mesh with gutters and
    /// pit, ball returns), which isolated worlds clone. Also holds the settled home poses.
    /// </summary>
    public sealed class LaneSource
    {
        public readonly Transform LaneRoot;
        public readonly SimSettings Settings;
        public readonly LaneFrame Frame;
        public readonly BoxCollider LaneCollider;
        public readonly Bounds PinSetterBounds;
        public readonly GameObject BallPrefab, PinPrefab;
        public readonly float BallRadius;
        public readonly Pose3[] SpawnPoses = new Pose3[10];
        public readonly List<Collider> Statics = new List<Collider>();
        public readonly List<string> MaterialProblems = new List<string>();
        public Pose3[] HomePoses;

        public LaneSource(Transform laneRoot, SimSettings settings)
        {
            LaneRoot = laneRoot ?? throw new ArgumentNullException(nameof(laneRoot));
            Settings = settings;

            GameObject rack = Resources.Load<GameObject>(settings.Pins.Rack);
            PinPrefab = Resources.Load<GameObject>(settings.Pins.Prefab);
            BallPrefab = LoadChild(settings.Ball.Prefab);
            if (rack == null || PinPrefab == null)
                throw new InvalidOperationException("Resources prefabs '" + settings.Pins.Rack + "' / '" + settings.Pins.Prefab + "' not found.");

            LaneCollider = LaneParts.LaneCollider(laneRoot);
            PinSetterBounds = LaneParts.PinSetter(laneRoot).bounds;
            Frame = LaneFrame.FromScene(laneRoot, rack.transform, settings.Oil.OilLength);

            Transform spawn = LaneParts.Required(laneRoot, "PinSpawnPosition");
            for (int n = 1; n <= 10; n++)
            {
                Transform spot = rack.transform.Find("Pin" + n);
                if (spot == null) throw new InvalidOperationException("Rack template has no 'Pin" + n + "'.");
                // As ResetPins: the template is instantiated at PinSpawnPosition with identity rotation.
                SpawnPoses[n - 1] = new Pose3 { Position = spawn.position + spot.localPosition, Rotation = spot.localRotation };
            }

            SphereCollider sphere = BallPrefab.GetComponentInChildren<SphereCollider>();
            CapsuleCollider capsule = PinPrefab.GetComponentInChildren<CapsuleCollider>();
            if (sphere == null || BallPrefab.GetComponent<Rigidbody>() == null) throw new InvalidOperationException("Ball prefab needs a Rigidbody and a SphereCollider.");
            if (capsule == null || PinPrefab.GetComponent<Rigidbody>() == null) throw new InvalidOperationException("Pin prefab needs a Rigidbody and a CapsuleCollider.");
            Vector3 s = sphere.transform.lossyScale;
            BallRadius = sphere.radius * Mathf.Max(Mathf.Abs(s.x), Mathf.Abs(s.y), Mathf.Abs(s.z));
            if (Mathf.Abs(BallRadius - settings.Ball.Radius) > 1e-4f)
                MaterialProblems.Add("ball radius " + BallRadius + " m (expected " + settings.Ball.Radius + ")");
            MaterialProblems.AddRange(BodySetup.CheckMaterial(sphere, settings.Ball.Material, "ball"));
            foreach (CapsuleCollider c in PinPrefab.GetComponentsInChildren<CapsuleCollider>(true))
                MaterialProblems.AddRange(BodySetup.CheckMaterial(c, settings.Pins.Material, "pin capsule"));

            // Static colliders around the lane: ±2 m lateral, 1.5 m below to 2 m above, release line − 1 m to lane end + 3 m.
            float zMid = 0.5f * (Frame.LaneEndZ + 3f - 1f);
            Vector3 centre = Frame.ToWorldPoint(new Vector3(0f, 0.25f, zMid));
            Vector3 half = new Vector3(2f, 1.75f, 0.5f * (Frame.LaneEndZ + 4f));
            foreach (Collider c in Physics.OverlapBox(centre, half, Frame.Rotation, ~0, QueryTriggerInteraction.Collide))
                if (!c.isTrigger && c.attachedRigidbody == null && c.enabled)
                    Statics.Add(c);
            Statics.Sort((a, b) => string.CompareOrdinal(PathOf(a.transform), PathOf(b.transform)));
            if (!Statics.Contains(LaneCollider)) throw new InvalidOperationException("Lane collider not found among the statics.");
        }

        public List<string> StaticPaths()
        {
            var list = new List<string>();
            foreach (Collider c in Statics) list.Add(c.GetType().Name + " " + PathOf(c.transform));
            return list;
        }

        public static string PathOf(Transform t)
        {
            string path = t.name;
            for (Transform p = t.parent; p != null; p = p.parent) path = p.name + "/" + path;
            return path;
        }

        private static GameObject LoadChild(string path)
        {
            int slash = path.IndexOf('/');
            string res = slash < 0 ? path : path.Substring(0, slash);
            GameObject root = Resources.Load<GameObject>(res);
            if (root == null) throw new InvalidOperationException("Resources prefab '" + res + "' not found.");
            if (slash < 0) return root;
            Transform child = root.transform.Find(path.Substring(slash + 1));
            if (child == null) throw new InvalidOperationException("Prefab '" + res + "' has no child '" + path.Substring(slash + 1) + "'.");
            return child.gameObject;
        }
    }

    /// <summary>
    /// One simulation world for a lane: a ball and a 10-pin rack (from the game's Resources
    /// prefabs, with per-body physics applied), plus, in an isolated space, clones of the lane's
    /// static colliders, all in one physics scene. Removal ("parking") makes a body kinematic and
    /// moves it far below the lane. Dispose destroys everything it created and closes its scene.
    /// Poses are written through the Rigidbody only.
    /// </summary>
    public sealed class LaneRig : IDisposable
    {
        public const string RootName = "BowlingSimWorld";

        public readonly LaneSource Source;
        public readonly SimSettings Settings;
        public readonly LaneFrame Frame;
        public readonly ISimSpace Space;
        public readonly Scene Scene;
        public readonly PhysicsScene Physics;
        /// <summary>The lane collider this world's bodies touch (a clone in an isolated space).</summary>
        public readonly Collider LaneCollider;
        public readonly SimPin[] Pins = new SimPin[10];
        public readonly List<string> CloneProblems = new List<string>();

        public Rigidbody Ball { get; private set; }
        public SphereCollider BallCollider { get; private set; }
        public float BallRadius => Source.BallRadius;
        public bool BallParked { get; private set; }

        private readonly GameObject root;
        private readonly CollisionDetectionMode ballCcd, pinCcd;
        private readonly float laneContactOffset;
        private bool disposed;

        /// <param name="poses">Pin poses (null = the rack template's spawn poses).</param>
        /// <param name="masses">Pin masses (null = default).</param>
        /// <param name="sleep">Put the pins to sleep (true for a settled rack).</param>
        public LaneRig(LaneSource source, ISimSpace space, Pose3[] poses, float[] masses, bool sleep)
        {
            Source = source;
            Settings = source.Settings;
            Frame = source.Frame;
            Space = space;
            ballCcd = BodySetup.ParseCcd(Settings.Ball.CollisionDetection);
            pinCcd = BodySetup.ParseCcd(Settings.Pins.CollisionDetection);

            Scene = space.Create();
            Physics = space.PhysicsOf(Scene);
            root = new GameObject(RootName) { hideFlags = HideFlags.DontSave };
            if (root.scene != Scene) SceneManager.MoveGameObjectToScene(root, Scene);

            if (space.Isolated)
            {
                foreach (Collider c in source.Statics)
                {
                    Collider clone = CloneStatic(c, root.transform);
                    if (c == source.LaneCollider) LaneCollider = clone;
                }
            }
            else LaneCollider = source.LaneCollider;
            laneContactOffset = LaneCollider.contactOffset;
            LaneCollider.contactOffset = Settings.LaneSurface.ContactOffset;

            GameObject ballGo = Object.Instantiate(source.BallPrefab, ParkPosition(0), Quaternion.identity, root.transform);
            ballGo.name = "SimBall";
            Ball = ballGo.GetComponent<Rigidbody>();
            BallCollider = ballGo.GetComponentInChildren<SphereCollider>();
            BodySetup.ApplyBall(Ball, Settings.Ball);
            Park(Ball, ParkPosition(0));
            BallParked = true;

            for (int n = 1; n <= 10; n++)
            {
                Pose3 pose = poses != null ? poses[n - 1] : source.SpawnPoses[n - 1];
                GameObject go = Object.Instantiate(source.PinPrefab, pose.Position, pose.Rotation, root.transform);
                go.name = "SimPin" + n;
                var pin = new SimPin
                {
                    Number = n,
                    Body = go.GetComponent<Rigidbody>(),
                    CountCollider = go.GetComponentInChildren<CapsuleCollider>(),
                };
                BodySetup.ApplyPin(pin.Body, Settings.Pins, masses != null ? masses[n - 1] : Settings.Pins.DefaultMass);
                Pins[n - 1] = pin;
            }
            // Contact modification needs the flag on both shapes of a pair in a freshly created
            // physics scene (in the long-lived default scene the lane's flag alone was enough, WP1.1).
            foreach (Collider c in Ball.GetComponentsInChildren<Collider>(true)) c.hasModifiableContacts = true;
            foreach (SimPin pin in Pins)
                foreach (Collider c in pin.Body.GetComponentsInChildren<Collider>(true)) c.hasModifiableContacts = true;
            UnityEngine.Physics.SyncTransforms();
            if (space.Isolated)
            {
                Collider[] clones = root.GetComponentsInChildren<Collider>(true);
                for (int i = 0; i < source.Statics.Count; i++)
                {
                    Bounds a = source.Statics[i].bounds, b = clones[i].bounds;
                    if ((a.min - b.min).magnitude > 1e-3f || (a.max - b.max).magnitude > 1e-3f)
                        CloneProblems.Add("clone bounds differ for " + LaneSource.PathOf(source.Statics[i].transform));
                }
            }
            if (sleep) foreach (SimPin pin in Pins) pin.Body.Sleep();
        }

        // ── Construction helpers ────────────────────────────────────────────

        private static Collider CloneStatic(Collider src, Transform parent)
        {
            var go = new GameObject("Static_" + src.name) { layer = src.gameObject.layer };
            go.transform.SetParent(parent, false);
            Transform t = src.transform;
            go.transform.SetPositionAndRotation(t.position, t.rotation);
            go.transform.localScale = t.lossyScale;
            Collider c;
            switch (src)
            {
                case BoxCollider b:
                    var nb = go.AddComponent<BoxCollider>(); nb.size = b.size; nb.center = b.center; c = nb; break;
                case SphereCollider s:
                    var ns = go.AddComponent<SphereCollider>(); ns.radius = s.radius; ns.center = s.center; c = ns; break;
                case CapsuleCollider k:
                    var nk = go.AddComponent<CapsuleCollider>(); nk.radius = k.radius; nk.height = k.height; nk.direction = k.direction; nk.center = k.center; c = nk; break;
                case MeshCollider m:
                    var nm = go.AddComponent<MeshCollider>(); nm.cookingOptions = m.cookingOptions; nm.convex = m.convex; nm.sharedMesh = m.sharedMesh; c = nm; break;
                default:
                    throw new NotSupportedException("Cannot clone static collider " + src.GetType().Name + " on " + src.name);
            }
            c.sharedMaterial = src.sharedMaterial;
            c.contactOffset = src.contactOffset;
            return c;
        }

        // ── Stepping, release, removal ──────────────────────────────────────

        public void Simulate(float dt) => Physics.Simulate(dt);

        /// <summary>Releases the ball with the given world state.</summary>
        public void ReleaseBall(BodyState world)
        {
            Unpark(Ball, ballCcd);
            Place(Ball, world.Position, Quaternion.identity);
            Ball.linearVelocity = world.LinearVelocity;
            Ball.angularVelocity = world.AngularVelocity;
            Ball.WakeUp();
            BallParked = false;
        }

        public void ParkBall()
        {
            Park(Ball, ParkPosition(0));
            BallParked = true;
        }

        public void ParkPin(SimPin pin)
        {
            Park(pin.Body, ParkPosition(pin.Number));
            pin.Parked = true;
        }

        /// <summary>Removes all pins from the lane (for probes that need a clear lane).</summary>
        public void ParkAllPins()
        {
            foreach (SimPin pin in Pins) ParkPin(pin);
        }

        /// <summary>
        /// Puts the pins at <paramref name="poses"/> with the given masses, at rest and asleep, for
        /// reuse of this world ("teleport" reset; history-dependent, kept for the audit). Every body
        /// is first parked and one step simulated with nothing in contact, which drops the contact
        /// pairs of the previous trial.
        /// </summary>
        public void ResetDeck(Pose3[] poses, float[] masses)
        {
            ParkBall();
            foreach (SimPin pin in Pins) ParkPin(pin);
            Simulate(Settings.Dt);
            foreach (SimPin pin in Pins)
            {
                Unpark(pin.Body, pinCcd);
                Place(pin.Body, poses[pin.Number - 1].Position, poses[pin.Number - 1].Rotation);
                BodySetup.SetMass(pin.Body, masses != null ? masses[pin.Number - 1] : Settings.Pins.DefaultMass);
                pin.Parked = false;
            }
            foreach (SimPin pin in Pins) pin.Body.Sleep();
        }

        private Vector3 ParkPosition(int index) => Frame.ToWorldPoint(new Vector3(2f * index, -50f, -10f));

        private static void Park(Rigidbody rb, Vector3 position)
        {
            if (!rb.isKinematic)
            {
                rb.linearVelocity = Vector3.zero;
                rb.angularVelocity = Vector3.zero;
                rb.collisionDetectionMode = CollisionDetectionMode.ContinuousSpeculative;   // kinematic-safe
                rb.isKinematic = true;
            }
            rb.position = position;
        }

        private static void Unpark(Rigidbody rb, CollisionDetectionMode ccd)
        {
            if (!rb.isKinematic) return;
            rb.isKinematic = false;
            rb.collisionDetectionMode = ccd;
        }

        /// <summary>Teleports a dynamic body (Rigidbody pose only; the Transform follows on the next step).</summary>
        public static void Place(Rigidbody rb, Vector3 position, Quaternion rotation)
        {
            rb.position = position;
            rb.rotation = rotation;
            rb.linearVelocity = Vector3.zero;
            rb.angularVelocity = Vector3.zero;
        }

        public Pose3[] PinPoses()
        {
            var poses = new Pose3[10];
            foreach (SimPin pin in Pins) poses[pin.Number - 1] = new Pose3 { Position = pin.Body.position, Rotation = pin.Body.rotation };
            return poses;
        }

        // ── State hash ──────────────────────────────────────────────────────

        /// <summary>FNV-1a over the bit patterns of the ball and pin poses.</summary>
        public string StateHash()
        {
            ulong h = 14695981039346656037UL;
            void Add(float f)
            {
                uint bits = (uint)BitConverter.SingleToInt32Bits(f);
                for (int k = 0; k < 4; k++) { h ^= (bits >> (8 * k)) & 0xFF; h *= 1099511628211UL; }
            }
            void AddBody(Rigidbody rb)
            {
                Vector3 p = rb.position; Quaternion q = rb.rotation;
                Add(p.x); Add(p.y); Add(p.z); Add(q.x); Add(q.y); Add(q.z); Add(q.w);
            }
            AddBody(Ball);
            foreach (SimPin pin in Pins) AddBody(pin.Body);
            return h.ToString("x16");
        }

        // ── Cleanup ─────────────────────────────────────────────────────────

        public void Dispose()
        {
            if (disposed) return;
            disposed = true;
            if (!Space.Isolated && Source.LaneCollider != null) Source.LaneCollider.contactOffset = laneContactOffset;
            if (root != null) Object.DestroyImmediate(root);
            Space.Close(Scene);
        }

        /// <summary>Destroys world roots left behind in the open scenes (e.g. by a domain reload mid-run).</summary>
        public static int DestroyOrphans()
        {
            int n = 0;
            foreach (GameObject go in Object.FindObjectsByType<GameObject>(FindObjectsInactive.Include, FindObjectsSortMode.None))
                if (go != null && go.transform.parent == null && (go.name == RootName || go.name == "SimBall" || go.name.StartsWith("SimPin", StringComparison.Ordinal)))
                {
                    Object.DestroyImmediate(go);
                    n++;
                }
            return n;
        }
    }

    public sealed class RackSettleRecord
    {
        public int Steps;
        public float Dt;
        public float MaxDrop, MaxPlanarShift, MaxTilt;
        public int Asleep;
    }
}
