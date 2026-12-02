using System.Collections.Generic;
using System.Globalization;
using System.Text;
using Unity.Collections;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace ExeudVR.BowlingSim
{
    /// <summary>
    /// WP1.1 spike. Verifies, in edit mode, on the real BowlingSim scene:
    ///   1. Physics.Simulate advances rigidbodies with SimulationMode.Script.
    ///   2. Physics.ContactModifyEvent (or the CCD variant) fires during those steps.
    ///   3. Whether hasModifiableContacts on the lane collider alone is enough for
    ///      ball-lane pairs to arrive, or the ball collider must be flagged too.
    ///   4. Whether SetDynamicFriction in the callback measurably changes ball motion.
    ///
    /// Runs synchronously. Spawns a ball (Resources/Balls "Ten lb") and a pin rack
    /// (Resources/PinPackEmpty layout + Resources/Pin), throws the ball down Lane2,
    /// samples z(t) and speed(t), then destroys everything it spawned and restores the
    /// previous simulation mode. The scene is never saved.
    ///
    /// No gameplay scripts run because nothing enters play mode.
    /// </summary>
    public static class SpikeProbe
    {
        // ── Tuning ──────────────────────────────────────────────────────────
        private const float BallRadius = 0.2159f / 2f;
        private const float BallMass = 4.536f;
        private const float ThrowSpeed = 8f;
        private const float Dt = 0.01f;
        private const int Steps = 350;                 // 3.5 s of simulated time
        private const float SampleEvery = 0.25f;       // sim seconds between samples
        private const float ModifiedFriction = 0.04f;  // the oiled-zone target
        private const string LanePath = "BowlingLanes3up/Lane2";

        // ── Contact-modify observation (static: the callback may run off-thread) ──
        private static int laneColliderId;
        private static int ballColliderId;
        private static bool applyFriction;
        private static int totalPairs, laneBallPairs, laneBallPoints, setFrictionCalls;
        private static int totalPairsCCD, laneBallPairsCCD;

        private struct Sample
        {
            public float T, Z, X, Speed;
        }

        // ── Contact modification ────────────────────────────────────────────

        private static void OnModify(PhysicsScene scene, NativeArray<ModifiableContactPair> pairs)
        {
            for (int p = 0; p < pairs.Length; p++)
            {
                totalPairs++;
                ModifiableContactPair pair = pairs[p];
                bool laneInvolved = pair.colliderInstanceID == laneColliderId || pair.otherColliderInstanceID == laneColliderId;
                bool ballInvolved = pair.colliderInstanceID == ballColliderId || pair.otherColliderInstanceID == ballColliderId;
                if (!laneInvolved || !ballInvolved) continue;

                laneBallPairs++;
                laneBallPoints += pair.contactCount;
                if (!applyFriction) continue;

                for (int i = 0; i < pair.contactCount; i++)
                {
                    pair.SetDynamicFriction(i, ModifiedFriction);
                    pair.SetStaticFriction(i, ModifiedFriction);
                    setFrictionCalls++;
                }
            }
        }

        private static void OnModifyCCD(PhysicsScene scene, NativeArray<ModifiableContactPair> pairs)
        {
            for (int p = 0; p < pairs.Length; p++)
            {
                totalPairsCCD++;
                ModifiableContactPair pair = pairs[p];
                bool laneInvolved = pair.colliderInstanceID == laneColliderId || pair.otherColliderInstanceID == laneColliderId;
                bool ballInvolved = pair.colliderInstanceID == ballColliderId || pair.otherColliderInstanceID == ballColliderId;
                if (!laneInvolved || !ballInvolved) continue;

                laneBallPairsCCD++;
                if (!applyFriction) continue;

                for (int i = 0; i < pair.contactCount; i++)
                {
                    pair.SetDynamicFriction(i, ModifiedFriction);
                    pair.SetStaticFriction(i, ModifiedFriction);
                    setFrictionCalls++;
                }
            }
        }

        private static void ResetCounters()
        {
            totalPairs = laneBallPairs = laneBallPoints = setFrictionCalls = 0;
            totalPairsCCD = laneBallPairsCCD = 0;
        }

        // ── Entry point ─────────────────────────────────────────────────────

        /// <summary>Runs the full spike. Returns a human-readable report. Throws on setup failure.</summary>
        public static string RunFull()
        {
            if (Application.isPlaying)
                throw new System.InvalidOperationException("SpikeProbe is edit-mode only.");

            if (SceneManager.GetActiveScene().name != "BowlingSim")
                throw new System.InvalidOperationException(
                    "Open the BowlingSim scene first (Assets/Experiences/Bowling/Scenes/BowlingSim.unity).");

            var report = new StringBuilder();
            var spawned = new List<GameObject>();
            SimulationMode previousMode = Physics.simulationMode;

            GameObject lane = GameObject.Find(LanePath);
            if (lane == null) throw new System.InvalidOperationException("Lane not found at '" + LanePath + "'.");

            Transform laneSurface = lane.transform.Find("Lane");
            Transform releaseLine = lane.transform.Find("ReleaseLine");
            Transform pinSpawn = lane.transform.Find("PinSpawnPosition");
            if (laneSurface == null || releaseLine == null || pinSpawn == null)
                throw new System.InvalidOperationException("Lane is missing Lane / ReleaseLine / PinSpawnPosition children.");

            BoxCollider laneCol = laneSurface.GetComponent<BoxCollider>();
            if (laneCol == null) throw new System.InvalidOperationException("Lane object has no BoxCollider.");

            laneColliderId = laneCol.GetInstanceID();
            ballColliderId = 0;
            applyFriction = false;

            GameObject ball = null;
            Vector3 startPos = Vector3.zero;
            Vector3 downLane = laneSurface.up.normalized;   // lane quad local +y maps down-lane

            try
            {
                Physics.simulationMode = SimulationMode.Script;
                Physics.ContactModifyEvent += OnModify;
                Physics.ContactModifyEventCCD += OnModifyCCD;

                // ── Spawn ball ────────────────────────────────────────────
                GameObject ballsPrefab = Resources.Load<GameObject>("Balls");
                Transform tenLb = ballsPrefab != null ? ballsPrefab.transform.Find("Ten lb") : null;
                if (tenLb == null) throw new System.InvalidOperationException("Resources/Balls.prefab has no 'Ten lb' child.");

                float surfaceY = laneCol.bounds.max.y;
                startPos = new Vector3(releaseLine.position.x, surfaceY + BallRadius + 0.002f, releaseLine.position.z)
                           + downLane * 0.05f;

                ball = Object.Instantiate(tenLb.gameObject, startPos, Quaternion.identity);
                spawned.Add(ball);
                Rigidbody rb = ball.GetComponent<Rigidbody>();
                rb.mass = BallMass;
                ballColliderId = ball.GetComponentInChildren<Collider>().GetInstanceID();

                // ── Spawn pins from the template layout ───────────────────
                GameObject template = Resources.Load<GameObject>("PinPackEmpty");
                GameObject pinPrefab = Resources.Load<GameObject>("Pin");
                if (template == null || pinPrefab == null)
                    throw new System.InvalidOperationException("PinPackEmpty / Pin not found in Resources.");

                var pins = new List<GameObject>();
                foreach (Transform child in template.transform)
                {
                    Vector3 pos = pinSpawn.position + child.localPosition;   // template instanced with identity rotation, as in ResetPins
                    Quaternion rot = child.localRotation;
                    GameObject pin = Object.Instantiate(pinPrefab, pos, rot);
                    spawned.Add(pin);
                    pins.Add(pin);
                }

                Physics.SyncTransforms();

                // Diagnostics on what we just spawned.
                int pinsWithRigidbody = 0;
                foreach (GameObject pin in pins)
                    if (pin.GetComponent<Rigidbody>() != null) pinsWithRigidbody++;
                string setupInfo = "pins spawned " + pins.Count + " (" + pinsWithRigidbody + " with rigidbody on root)";
                if (pins.Count > 0)
                    setupInfo += "\n  pin0 at " + V(pins[0].transform.position) + "\n  ball start at " + V(startPos) +
                                 "\n  head-pin region z ≈ " + F(pinSpawn.position.z - 0.79f) + " (world)";

                bool laneFlagSet = false;
                bool ballFlagSet = false;
                List<Sample> control = null, modified = null;
                int controlLaneBallPairs, controlTotalPairs, controlTotalPairsCCD, controlLaneBallPairsCCD;
                bool pinsReacted = false;

                // ── Run A: control. Lane flagged only, friction untouched. ──
                laneCol.hasModifiableContacts = true;
                laneFlagSet = true;

                string pinDiagA, pinDiagB = "";
                control = Throw(startPos, downLane * ThrowSpeed, rb, pins, out pinDiagA, out pinsReacted);
                controlLaneBallPairs = laneBallPairs;
                controlTotalPairs = totalPairs;
                controlTotalPairsCCD = totalPairsCCD;
                controlLaneBallPairsCCD = laneBallPairsCCD;

                // ── Run B: friction modified. Add the ball flag only if the
                //    lane flag alone produced no ball-lane pairs. ──
                bool needBallFlag = controlLaneBallPairs == 0;
                if (needBallFlag)
                {
                    ball.GetComponentInChildren<Collider>().hasModifiableContacts = true;
                    ballFlagSet = true;
                }

                applyFriction = true;
                bool pinsReactedB = false;
                modified = Throw(startPos, downLane * ThrowSpeed, rb, pins, out pinDiagB, out pinsReactedB);
                applyFriction = false;
                pinsReacted |= pinsReactedB;

                // ── Verdicts ──────────────────────────────────────────────
                float travel = control.Count > 0 ? control[control.Count - 1].Z - control[0].Z : 0f;
                bool simAdvanced = travel > 5f;
                bool callbackFired = controlTotalPairs > 0 || controlLaneBallPairs > 0 || controlTotalPairsCCD > 0;
                bool laneFlagSufficient = controlLaneBallPairs > 0 || controlLaneBallPairsCCD > 0;
                bool ccdInvolved = controlLaneBallPairsCCD > 0;

                float vControl = MeanSpeedInWindow(control, 1.0f, 1.5f);
                float vModified = MeanSpeedInWindow(modified, 1.0f, 1.5f);
                bool frictionDiffers = vControl > 0f && vModified > 0f &&
                                       Mathf.Abs(vControl - vModified) / vControl > 0.05f;

                report.AppendLine("=== BowlingSim WP1.1 spike report ===");
                report.AppendLine("Scene: " + SceneManager.GetActiveScene().name + "   lane: " + LanePath);
                report.AppendLine("dt " + Dt + " s, " + Steps + " steps per throw, ball Ten lb at " + BallMass + " kg, release speed " + ThrowSpeed + " m/s");
                report.AppendLine(setupInfo);
                report.AppendLine("");
                report.AppendLine("1. Edit-mode simulation advances physics : " + Verdict(simAdvanced,
                    "ball travelled " + F(travel) + " m in run A"));
                report.AppendLine("2. ContactModifyEvent fires in edit mode : " + Verdict(callbackFired,
                    "pairs seen in run A: regular " + controlTotalPairs + ", CCD " + controlTotalPairsCCD +
                    ", lane-ball (regular) " + controlLaneBallPairs + ", lane-ball (CCD) " + controlLaneBallPairsCCD));
                report.AppendLine("3. Lane-only flag reaches ball contacts  : " + Verdict(laneFlagSufficient,
                    laneFlagSufficient ? "ball-lane pairs arrived with only the lane flagged"
                                       : "no ball-lane pairs until the ball collider was flagged too"));
                report.AppendLine("   note: CCD pairs observed = " + ccdInvolved +
                    " (ball uses ContinuousSpeculative; subscribe to ContactModifyEventCCD if CCD pairs dominate)");
                report.AppendLine("4. SetDynamicFriction changes motion     : " + Verdict(frictionDiffers,
                    "mean speed 1.0-1.5 s: control " + F(vControl) + " m/s vs mu=0.04 applied " + F(vModified) + " m/s" +
                    " (friction set calls in run B: " + setFrictionCalls + ")"));
                report.AppendLine("5. Pins react                            : " + Verdict(pinsReacted, "a pin moved more than 2 cm"));
                report.AppendLine("   run A pins: " + pinDiagA);
                report.AppendLine("   run B pins: " + pinDiagB);
                report.AppendLine("6. Flags used: lane " + laneFlagSet + ", ball " + ballFlagSet);
                report.AppendLine("");
                report.AppendLine("Sample trace (t, ball z, ball x, speed) — run A control / run B mu=0.04:");
                for (int i = 0; i < control.Count; i++)
                {
                    string b = i < modified.Count
                        ? "  |  " + F(modified[i].Z) + "  " + F(modified[i].X) + "  " + F(modified[i].Speed)
                        : "";
                    report.AppendLine("  t " + F(control[i].T) + "   z " + F(control[i].Z) + "   x " + F(control[i].X) + "   v " + F(control[i].Speed) + b);
                }
                report.AppendLine("");
                report.AppendLine("Positions are world z. Oil boundary is about 12.4 m past the release line;");
                report.AppendLine("the pins start about 18.3 m past it.");

                return report.ToString();
            }
            finally
            {
                Physics.ContactModifyEvent -= OnModify;
                Physics.ContactModifyEventCCD -= OnModifyCCD;
                applyFriction = false;
                foreach (GameObject go in spawned)
                    if (go != null) Object.DestroyImmediate(go);
                if (laneCol != null) laneCol.hasModifiableContacts = false;
                Collider bc = ball != null ? ball.GetComponentInChildren<Collider>() : null;
                if (bc != null) bc.hasModifiableContacts = false;
                Physics.simulationMode = previousMode;
            }
        }

        // ── One throw ───────────────────────────────────────────────────────

        private static List<Sample> Throw(Vector3 startPos, Vector3 velocity,
                                          Rigidbody rb, List<GameObject> pins, out string pinDiag, out bool pinsReacted)
        {
            ResetCounters();

            // Teleport the ball back to the start and launch it.
            rb.position = startPos;
            rb.rotation = Quaternion.identity;
            rb.linearVelocity = Vector3.zero;
            rb.angularVelocity = Vector3.zero;
            rb.WakeUp();
            Physics.SyncTransforms();
            rb.linearVelocity = velocity;

            // Pin baselines straight from the spawned objects (no scene scan).
            var pinStart = new Vector3[pins.Count];
            var pinBodies = new Rigidbody[pins.Count];
            for (int i = 0; i < pins.Count; i++)
            {
                pinStart[i] = pins[i].transform.position;
                pinBodies[i] = pins[i].GetComponent<Rigidbody>();
            }

            var samples = new List<Sample>();
            float nextSample = 0f;
            float maxXDrift = 0f;
            for (int i = 0; i < Steps; i++)
            {
                Physics.Simulate(Dt);
                float t = (i + 1) * Dt;
                maxXDrift = Mathf.Max(maxXDrift, Mathf.Abs(rb.position.x - startPos.x));
                if (t >= nextSample - 1e-6f)
                {
                    samples.Add(new Sample { T = t, Z = rb.position.z, X = rb.position.x, Speed = rb.linearVelocity.magnitude });
                    nextSample += SampleEvery;
                }
            }

            // Pin diagnostics: how far did each pin move, where is pin0 now, is it awake?
            float maxMove = 0f; int moved = 0;
            for (int i = 0; i < pins.Count; i++)
            {
                if (pins[i] == null) continue;
                float d = (pins[i].transform.position - pinStart[i]).magnitude;
                maxMove = Mathf.Max(maxMove, d);
                if (d > 0.02f) moved++;
            }
            pinsReacted = moved > 0;
            pinDiag = moved + "/" + pins.Count + " pins moved > 2 cm, max displacement " + F(maxMove) + " m";
            if (pins.Count > 0 && pins[0] != null)
            {
                Rigidbody p0 = pinBodies[0];
                pinDiag += "\n  pin0: start " + V(pinStart[0]) + " → end " + V(pins[0].transform.position) +
                           (p0 != null ? "  asleep " + p0.IsSleeping() + "  kinematic " + p0.isKinematic : "  NO RIGIDBODY ON ROOT");
            }
            pinDiag += "\n  ball lateral drift from release x: " + F(maxXDrift) + " m";

            return samples;
        }

        // ── Helpers ─────────────────────────────────────────────────────────

        private static float MeanSpeedInWindow(List<Sample> samples, float t0, float t1)
        {
            float sum = 0f; int n = 0;
            foreach (Sample s in samples)
                if (s.T >= t0 && s.T <= t1) { sum += s.Speed; n++; }
            return n > 0 ? sum / n : -1f;
        }

        private static string Verdict(bool pass, string detail) => (pass ? "PASS" : "FAIL") + "  (" + detail + ")";

        private static string F(float v) => v.ToString("0.###", CultureInfo.InvariantCulture);

        private static string V(Vector3 v) => "(" + F(v.x) + ", " + F(v.y) + ", " + F(v.z) + ")";
    }
}
