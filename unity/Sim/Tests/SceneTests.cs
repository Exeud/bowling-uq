using System.Collections.Generic;
using ExeudVR.BowlingSim.EditorTools;
using NUnit.Framework;
using UnityEngine;

namespace ExeudVR.BowlingSim.Tests
{
    /// <summary>
    /// Tests on the real BowlingSim scene (opened in edit mode; never saved). One runner (and one
    /// rack settle) is shared by the fixture; every trial runs in its own preview physics scene.
    /// </summary>
    public class SceneTests
    {
        private SimSettings settings;
        private SimRunner runner;

        [OneTimeSetUp]
        public void SetUp()
        {
            settings = new SimSettings();
            runner = BowlingSimBatch.CreateRunner(settings);
        }

        [OneTimeTearDown]
        public void TearDown() => runner?.Dispose();

        private static RunInput Input(float v, float x0, float h0, float thetaDeg, float omega, long id = 0) =>
            new RunInput { RunId = id, Release = new Release { V = v, X0 = x0, H0 = h0, Theta = thetaDeg * Mathf.Deg2Rad, OmegaZ = omega } };

        // ── WP1.3 lane frame ────────────────────────────────────────────────

        [Test]
        public void LaneFrameMatchesTheScene()
        {
            LaneFrame f = runner.Frame;
            Debug.Log("[BowlingSim] Lane2 frame: " + SimJson.Serialize(f.ToRecord(), false));
            Assert.AreEqual(0.525f, f.HalfWidth, 1e-3f, "half-width");
            Assert.AreEqual(12.44f, f.OilBoundaryZ, 1e-4f, "oil boundary");
            Assert.AreEqual(18.29f, f.HeadPinZ, 0.02f, "head pin");
            Assert.AreEqual(19.28f, f.LaneEndZ, 0.02f, "lane end");
            Assert.AreEqual(0f, f.HeadPinX, 1e-3f, "head pin on the collider centreline");
            Assert.AreEqual(-0.005f, f.ReleaseLineOffsetY, 1e-3f, "ReleaseLine is 5 mm below the collider top");
            Assert.AreEqual(1f, Vector3.Dot(f.Up, Vector3.up), 1e-5f);
            Assert.AreEqual(1f, Vector3.Dot(f.Forward, Vector3.forward), 1e-5f);
            // Surface = collider top: a point on the origin is on the top face of the lane box.
            Bounds b = runner.Source.LaneCollider.bounds;
            Assert.AreEqual(b.max.y, f.Origin.y, 1e-4f);
        }

        [Test]
        public void RackSettlesAsleepAndBodiesUseTheHarnessValues()
        {
            Assert.AreEqual(10, runner.SettleRecord.Asleep);
            Assert.Less(runner.SettleRecord.MaxDrop, 0.02f);
            Assert.AreEqual(4.536f, runner.BallRecord.Mass, 1e-5f);
            Assert.AreEqual(0f, runner.BallRecord.LinearDamping);
            Assert.AreEqual(0.005f, runner.BallRecord.AngularDamping, 1e-7f);
            Assert.AreEqual(50f, runner.BallRecord.MaxAngularVelocity);
            Assert.AreEqual("ContinuousSpeculative", runner.BallRecord.CollisionDetection);
            Assert.AreEqual(1.6f, runner.PinRecord.Mass, 1e-5f);
            Assert.IsEmpty(runner.Source.MaterialProblems);
            Assert.IsEmpty(runner.GlobalProblems);
        }

        // ── WP1.4 lane surface ──────────────────────────────────────────────

        [Test]
        public void ContactFrictionEqualsTheOilPatternAtTheContact()
        {
            // PhysX friction on the ball (so the callback sets μ(z)), sliding across the oil line.
            LaneRig rig = runner.OpenHomeWorld(false);
            runner.Surface.ZeroWatchedFriction = false;
            runner.Surface.StartCapture(400);
            float r = rig.BallRadius;
            rig.ReleaseBall(ReleaseKinematics.ToWorld(new BodyState
            {
                Position = new Vector3(0f, r + 0.0005f, settings.Oil.OilLength - 1f), LinearVelocity = new Vector3(0f, 0f, 5f),
            }, rig.Frame));
            for (int i = 0; i < 50; i++) runner.StepPhysics();
            List<Vector4> points = runner.Surface.StopCapture();

            Assert.Greater(points.Count, 20);
            bool sawOil = false, sawDry = false;
            foreach (Vector4 p in points)
            {
                float expected = settings.Oil.Mu(p.x);
                Assert.AreEqual(expected, p.y, 1e-7f, "μ set at z " + p.x);
                Assert.AreEqual(expected, p.z, 1e-7f, "μ read back at z " + p.x);
                Assert.AreEqual(settings.Oil.Restitution, p.w, 1e-7f);
                sawOil |= p.x < settings.Oil.OilLength;
                sawDry |= p.x >= settings.Oil.OilLength;
            }
            Assert.IsTrue(sawOil && sawDry, "contacts on both sides of the oil line");
        }

        // ── WP1.6 surface probes ────────────────────────────────────────────

        [TestCase(2f, 0.04f)]
        [TestCase(13.5f, 0.20f)]
        public void EffectiveFrictionMatchesTheSetValue(float z0, float mu)
        {
            float r = runner.Source.BallRadius;
            List<SurfaceProbes.Sample> s = SurfaceProbes.Throw(runner, new Vector3(0f, r + 0.0005f, z0), new Vector3(0f, 0f, 3f), Vector3.zero, 3f);
            SurfaceProbes.FitSkid(s, 9.81f, r, 0.4f, out float muV, out float muW, out float roll);
            Assert.AreEqual(mu, muV, SurfaceProbes.FrictionTolerance * mu, "μ_eff from deceleration");
            Assert.AreEqual(mu, muW, SurfaceProbes.FrictionTolerance * mu, "μ_eff from spin-up");
            Assert.Less(Mathf.Abs(roll), 0.01f, "no rolling resistance");
        }

        [TestCase(10f)]
        [TestCase(30f)]
        public void FrictionOpposesTheSlipVector(float omega)
        {
            float r = runner.Source.BallRadius;
            var v = new Vector3(0f, 0f, 3f);
            var w = new Vector3(0f, 0f, omega);
            List<SurfaceProbes.Sample> s = SurfaceProbes.Throw(runner, new Vector3(0f, r + 0.0005f, 2f), v, w, 0.4f);
            float ax = -SurfaceProbes.Slope(s, 0.05f, 0.3f, x => x.Vx), az = -SurfaceProbes.Slope(s, 0.05f, 0.3f, x => x.Vz);
            Vector2 u = ReleaseKinematics.PlanarSlip(v, w, r).normalized * settings.Oil.MuOil * 9.81f;
            Assert.AreEqual(u.x, ax, 0.03f * Mathf.Abs(u.x) + 1e-3f, "lateral");
            Assert.AreEqual(u.y, az, 0.03f * Mathf.Abs(u.y) + 1e-3f, "down-lane");
        }

        [Test]
        public void DropReboundsOnceWithTheLaneRestitution()
        {
            float r = runner.Source.BallRadius;
            List<SurfaceProbes.Sample> s = SurfaceProbes.Throw(runner, new Vector3(0f, r + 0.2f, 5f), Vector3.zero, Vector3.zero, 1f);
            SurfaceProbes.Drop(s, r, out _, out float vOut, out _, out int rebounds, out _, out _);
            Assert.AreEqual(settings.Oil.Restitution, vOut / Mathf.Sqrt(2f * 9.81f * 0.2f), 0.25f * settings.Oil.Restitution);
            Assert.AreEqual(1, rebounds);
        }

        // ── WP1.7 pin counter and sanity ────────────────────────────────────

        [Test]
        public void SettledRackCountsZeroAndEachFlatPinSetsItsBit()
        {
            LaneRig rig = runner.OpenHomeWorld(true);
            PinCount c0 = PinCounter.Count(rig);
            Assert.AreEqual(0, c0.Down);
            Assert.AreEqual(0, c0.DownTilt);
            foreach (SimPin pin in rig.Pins)
            {
                Pose3 home = runner.Source.HomePoses[pin.Number - 1];
                LaneRig.Place(pin.Body, home.Position + rig.Frame.Up * 0.1f, Quaternion.AngleAxis(90f, rig.Frame.Forward) * home.Rotation);
                Physics.SyncTransforms();
                PinCount c = PinCounter.Count(rig);
                Assert.AreEqual(1 << (pin.Number - 1), c.Mask, "bounds test, pin " + pin.Number);
                Assert.AreEqual(1 << (pin.Number - 1), c.MaskTilt, "tilt test, pin " + pin.Number);
                LaneRig.Place(pin.Body, home.Position, home.Rotation);
                Physics.SyncTransforms();
            }
        }

        [Test]
        public void SideExitIsRemovedAtTheEightyPercentLine()
        {
            RunOutput o = runner.Run(Input(8f, 0.4f, 0.15f, 3f, 0f));
            Assert.AreEqual("side", o.ExitReason);
            Assert.IsTrue(o.Gutter);
            float vxDt = 8f * Mathf.Sin(3f * Mathf.Deg2Rad) * settings.Dt;
            Assert.GreaterOrEqual(Mathf.Abs(o.ExitX.Value), 0.5898f);
            Assert.LessOrEqual(Mathf.Abs(o.ExitX.Value), 0.5898f + 2f * vxDt);
            Assert.AreEqual(0, o.PinsDown);
            Assert.IsFalse(o.Timeout);
        }

        [Test]
        public void StraightBallHitsTheHeadPinAndSettles()
        {
            RunOutput o = runner.Run(Input(8f, 0f, 0.15f, 0f, 0f));
            Assert.IsNull(o.Error);
            Assert.AreEqual(0f, o.EntryX.Value, 0.005f);
            Assert.IsTrue((o.PinMask & 1) != 0, "head pin down");
            Assert.IsFalse(o.Timeout);
            Assert.IsFalse(o.CounterDisagree);
            Assert.AreEqual(1, o.Rebounds);
        }

        [Test]
        public void MoreSpinHooksFurtherLeft()
        {
            float previous = float.PositiveInfinity;
            foreach (float w in new[] { 0f, 10f, 20f })
            {
                RunOutput o = runner.Run(Input(8f, 0.15f, 0.15f, 0f, w));
                Assert.IsTrue(o.EntryX.HasValue, "reaches the pins at omega " + w);
                Assert.Less(o.EntryX.Value, previous, "omega " + w);
                previous = o.EntryX.Value;
            }
        }

        // ── WP1.11 determinism ──────────────────────────────────────────────

        [Test]
        public void TrialsAreBitIdenticalRegardlessOfHistory()
        {
            List<RunInput> inputs = DeterminismAudit.AuditInputs(3);
            var first = new List<string>();
            foreach (RunInput i in inputs) first.Add(SimJson.Comparable(runner.Run(i)));
            for (int k = inputs.Count - 1; k >= 0; k--)
                Assert.AreEqual(first[k], SimJson.Comparable(runner.Run(inputs[k])), "same runner, reversed order, run " + k);
            using SimRunner fresh = BowlingSimBatch.CreateRunner(settings.Clone());
            Assert.AreEqual(first[2], SimJson.Comparable(fresh.Run(inputs[2])), "fresh runner");
        }
    }
}
