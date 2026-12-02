using System;
using System.Collections.Generic;
using System.Diagnostics;
using UnityEngine;
using Object = UnityEngine.Object;

namespace ExeudVR.BowlingSim
{
    /// <summary>
    /// Runs trials on one lane (plan §2.5): world → release → simulate loop → outcome.
    ///
    /// Construction measures the lane (<see cref="LaneSource"/>), asserts the globals and the
    /// materials, and settles the rack once in its own world to get the home poses. Each trial
    /// then gets a new world (reset mode "fresh_scene"; with an isolated space this is a new
    /// physics scene) holding the ball and the rack at home + the deck perturbation, asleep.
    /// Dispose restores everything. Synchronous; the user's scene is never modified or saved
    /// when the space is isolated.
    /// </summary>
    public sealed class SimRunner : IDisposable
    {
        public readonly SimSettings Settings;
        public readonly ISimSpace Space;
        public readonly LaneSource Source;
        public readonly PhysicsGlobals Globals;
        public readonly List<string> GlobalProblems;

        public LaneRig Rig { get; private set; }
        public LaneSurface Surface { get; private set; }
        public TrialObserver Observer { get; private set; }
        public RackSettleRecord SettleRecord { get; private set; }
        public BodyRecord BallRecord { get; private set; }
        public BodyRecord PinRecord { get; private set; }

        private readonly SimulationMode previousMode;
        private readonly List<Rigidbody> frozen = new List<Rigidbody>();
        private readonly Stopwatch watch = new Stopwatch();
        private bool disposed;

        /// <param name="space">Where worlds live; use an isolated space for data.</param>
        /// <param name="globals">Actual globals (the Editor fills in what the runtime API cannot read).</param>
        /// <param name="allowMismatch">Run even if globals or materials differ (probes only; never for datasets).</param>
        public SimRunner(Transform laneRoot, SimSettings settings, ISimSpace space, PhysicsGlobals globals = null, bool allowMismatch = false)
        {
            List<string> problems = settings.Validate();
            if (problems.Count > 0) throw new ArgumentException("Invalid settings: " + string.Join("; ", problems));
            Settings = settings;
            Space = space ?? throw new ArgumentNullException(nameof(space));
            Globals = globals ?? PhysicsGlobals.CaptureRuntime();
            GlobalProblems = Globals.Compare(settings.Globals);
            if (GlobalProblems.Count > 0 && !allowMismatch)
                throw new InvalidOperationException("Physics globals differ from sim_settings: " + string.Join("; ", GlobalProblems));

            previousMode = Physics.simulationMode;
            try
            {
                Physics.simulationMode = SimulationMode.Script;
                LaneRig.DestroyOrphans();
                Source = new LaneSource(laneRoot, settings);
                if (Source.MaterialProblems.Count > 0 && !allowMismatch)
                    throw new InvalidOperationException("Materials differ from sim_settings: " + string.Join("; ", Source.MaterialProblems));

                if (!space.Isolated)
                    foreach (Rigidbody body in Object.FindObjectsByType<Rigidbody>(FindObjectsSortMode.InstanceID))
                        if (!body.isKinematic)
                        {
                            body.isKinematic = true;
                            frozen.Add(body);
                        }

                SettleRack();
            }
            catch
            {
                Dispose();
                throw;
            }
        }

        public static Transform FindLane(string lanePath)
        {
            GameObject lane = GameObject.Find(lanePath);
            if (lane == null) throw new InvalidOperationException("Lane '" + lanePath + "' not found in the open scene.");
            return lane.transform;
        }

        public LaneFrame Frame => Source.Frame;

        // ── Worlds ──────────────────────────────────────────────────────────

        private void SettleRack()
        {
            OpenWorld(null, null, false);
            BallRecord = BodySetup.Record(Rig.Ball, "ball");
            PinRecord = BodySetup.Record(Rig.Pins[0].Body, "pin");
            int steps = Mathf.CeilToInt(Settings.RackSettleTime / Settings.Dt);
            for (int i = 0; i < steps; i++) Rig.Simulate(Settings.Dt);

            Pose3[] homes = Rig.PinPoses();
            var record = new RackSettleRecord { Steps = steps, Dt = Settings.Dt };
            foreach (SimPin pin in Rig.Pins)
            {
                Vector3 d = Frame.ToLaneVector(homes[pin.Number - 1].Position - Source.SpawnPoses[pin.Number - 1].Position);
                record.MaxDrop = Mathf.Max(record.MaxDrop, -d.y);
                record.MaxPlanarShift = Mathf.Max(record.MaxPlanarShift, new Vector2(d.x, d.z).magnitude);
                record.MaxTilt = Mathf.Max(record.MaxTilt, Vector3.Angle(pin.Axis, Frame.Up) * Mathf.Deg2Rad);
                if (pin.Body.IsSleeping()) record.Asleep++;
            }
            Source.HomePoses = homes;
            SettleRecord = record;
            CloseWorld();
        }

        /// <summary>
        /// Opens a new world with the pins at <paramref name="poses"/> (null = rack template), closing
        /// the current one. Registers the lane surface and a fresh observer.
        /// </summary>
        public LaneRig OpenWorld(Pose3[] poses, float[] masses, bool sleep)
        {
            CloseWorld();
            Rig = new LaneRig(Source, Space, poses, masses, sleep);
            Surface = new LaneSurface(Rig.LaneCollider, Frame, Settings.Oil);
            Surface.Watch(Rig.BallCollider);
            Surface.ZeroWatchedFriction = Settings.Ball.LaneFriction == BallLaneFriction.Coulomb;
            Surface.Register();
            Observer = new TrialObserver(Rig);
            return Rig;
        }

        /// <summary>A world with the settled rack at home (asleep); pins parked when <paramref name="withPins"/> is false.</summary>
        public LaneRig OpenHomeWorld(bool withPins)
        {
            OpenWorld(Source.HomePoses, null, true);
            if (!withPins) Rig.ParkAllPins();
            return Rig;
        }

        public void CloseWorld()
        {
            Surface?.Dispose();
            Surface = null;
            Rig?.Dispose();
            Rig = null;
            Observer = null;
        }

        /// <summary>Home poses plus the deck offsets (lane x and z).</summary>
        public Pose3[] DeckPoses(DeckPerturbation deck)
        {
            var poses = (Pose3[])Source.HomePoses.Clone();
            if (deck == null) return poses;
            for (int i = 0; i < 10; i++)
            {
                float dx = deck.Dx != null ? deck.Dx[i] : 0f, dz = deck.Dz != null ? deck.Dz[i] : 0f;
                poses[i].Position += Frame.Right * dx + Frame.Forward * dz;
            }
            return poses;
        }

        // ── One trial, stepwise (for paced/visual use) ──────────────────────

        public void Begin(RunInput input)
        {
            string error = Check(input);
            if (error != null) throw new ArgumentException("run " + input.RunId + ": " + error);
            watch.Restart();
            Pose3[] poses = DeckPoses(input.Deck);
            float[] masses = input.Deck?.Mass;
            if (Settings.ResetMode == ResetModes.Teleport && Rig != null) Rig.ResetDeck(poses, masses);
            else OpenWorld(poses, masses, true);
            Surface.MuOilScale = input.Lane?.MuOilScale ?? 1f;
            Rig.ReleaseBall(ReleaseKinematics.ToWorld(input.Release, Frame, Rig.BallRadius));
            Surface.ResetCounters();
            Observer.Begin(input.RunId);
        }

        /// <summary>Advances one step. Returns true once the trial has settled or timed out.</summary>
        public bool Step()
        {
            StepPhysics();
            Observer.Step(Settings.Dt);
            return Observer.Settled;
        }

        /// <summary>One physics step plus the harness's ball–lane friction (if enabled).</summary>
        public void StepPhysics()
        {
            Rigidbody ball = Rig.Ball;
            bool active = !Rig.BallParked && Surface.ZeroWatchedFriction;
            Vector3 before = active ? ball.linearVelocity : Vector3.zero;
            Surface.ConsumeWatchedTouched();
            Rig.Simulate(Settings.Dt);
            if (active && Surface.ConsumeWatchedTouched())
                BallLaneFriction.Apply(ball, Rig.BallRadius, Frame, Settings.Oil, Surface.MuOilScale, before, Settings.Dt);
        }

        public RunOutput Finish()
        {
            RunOutput o = Observer.Fill();
            watch.Stop();
            o.WallMs = watch.Elapsed.TotalMilliseconds;
            return o;
        }

        // ── Whole trials ────────────────────────────────────────────────────

        public RunOutput Run(RunInput input)
        {
            string error = Check(input);
            if (error != null) return new RunOutput { RunId = input.RunId, Error = error };
            Begin(input);
            int maxSteps = Mathf.CeilToInt(Settings.TMax / Settings.Dt) + 1;
            for (int i = 0; i < maxSteps && !Step(); i++) { }
            return Finish();
        }

        /// <summary>Runs every input; <paramref name="progress"/> gets (done, total) and may return false to cancel.</summary>
        public List<RunOutput> RunAll(IList<RunInput> inputs, Func<int, int, bool> progress = null)
        {
            var outputs = new List<RunOutput>(inputs.Count);
            for (int i = 0; i < inputs.Count; i++)
            {
                if (progress != null && !progress(i, inputs.Count)) break;
                outputs.Add(Run(inputs[i]));
            }
            return outputs;
        }

        public static string Check(RunInput input)
        {
            if (input == null) return "null input";
            Release r = input.Release;
            if (r == null) return "missing release";
            if (!Finite(r.V) || !Finite(r.X0) || !Finite(r.H0) || !Finite(r.Theta) || !Finite(r.OmegaZ)) return "non-finite release value";
            if (r.H0 < 0f) return "h0 must be >= 0";
            if (r.V <= 0f) return "v must be positive";
            DeckPerturbation d = input.Deck;
            if (d != null)
            {
                if ((d.Dx != null && d.Dx.Length != 10) || (d.Dz != null && d.Dz.Length != 10) || (d.Mass != null && d.Mass.Length != 10))
                    return "deck arrays must have 10 entries";
                if (d.Mass != null) foreach (float m in d.Mass) if (!(m > 0f)) return "pin mass must be positive";
            }
            if (input.Lane != null && !(input.Lane.MuOilScale >= 0f)) return "mu_oil_scale must be >= 0";
            return null;
        }

        private static bool Finite(float f) => !float.IsNaN(f) && !float.IsInfinity(f);

        public void Dispose()
        {
            if (disposed) return;
            disposed = true;
            CloseWorld();
            foreach (Rigidbody body in frozen)
                if (body != null) body.isKinematic = false;
            frozen.Clear();
            Physics.simulationMode = previousMode;
        }
    }
}
