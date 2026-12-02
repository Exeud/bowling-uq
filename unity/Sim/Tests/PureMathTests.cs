using NUnit.Framework;
using UnityEngine;

namespace ExeudVR.BowlingSim.Tests
{
    public class ReleaseKinematicsTests
    {
        private const float R = 0.2159f / 2f;

        [Test]
        public void PositiveSpinSlipsTowardsPlusXSoFrictionHooksLeft()
        {
            Vector2 u = ReleaseKinematics.PlanarSlip(Vector3.zero, new Vector3(0f, 0f, 10f), R);
            Assert.AreEqual(10f * R, u.x, 1e-6f, "u_x = +omega_z r");
            Assert.AreEqual(0f, u.y, 1e-6f);
        }

        [Test]
        public void PureRollHasZeroSlip()
        {
            var v = new Vector3(0.4f, 0f, 7f);
            Vector3 w = ReleaseKinematics.RollingAngularVelocity(v, R);
            Assert.Less(ReleaseKinematics.PlanarSlip(v, w, R).magnitude, 1e-5f);
            Assert.Greater(w.x, 0f, "forward roll is about +x");
        }

        [Test]
        public void ReleaseIsPlacedAndAimedInTheLaneFrame()
        {
            var r = new Release { V = 8f, X0 = 0.2f, H0 = 0.15f, Theta = 3f * Mathf.Deg2Rad, OmegaZ = 12f };
            BodyState s = ReleaseKinematics.ToLane(r, R);
            Assert.AreEqual(new Vector3(0.2f, R + 0.15f, 0f), s.Position);
            Assert.AreEqual(8f, s.LinearVelocity.magnitude, 1e-5f);
            Assert.Greater(s.LinearVelocity.x, 0f, "positive theta aims towards +x");
            Assert.AreEqual(0f, s.LinearVelocity.y);
            Assert.AreEqual(new Vector3(0f, 0f, 12f), s.AngularVelocity);
        }

        [Test]
        public void WorldTransformFollowsARotatedLane()
        {
            // A lane running along world -x: forward = -x, up = +y, right = up x forward = +z.
            var f = new LaneFrame(new Vector3(5f, 1f, 2f), Vector3.forward, Vector3.up, Vector3.left, 0.525f, 0f, 19f, 18.29f, 0f, 12.44f);
            var r = new Release { V = 8f, X0 = 0.1f, H0 = 0f, Theta = 0f, OmegaZ = 10f };
            BodyState w = ReleaseKinematics.ToWorld(r, f, R);
            Assert.AreEqual(new Vector3(5f, 1f + R, 2.1f).ToString("F5"), w.Position.ToString("F5"));
            Assert.AreEqual(new Vector3(-8f, 0f, 0f).ToString("F5"), w.LinearVelocity.ToString("F5"));
            BodyState back = ReleaseKinematics.ToLane(w, f);
            Assert.AreEqual(ReleaseKinematics.ToLane(r, R).AngularVelocity.ToString("F5"), back.AngularVelocity.ToString("F5"));
        }
    }

    public class OilPatternTests
    {
        [Test]
        public void SharpStepAtTheOilLength()
        {
            var p = new OilPattern();
            Assert.AreEqual(0.04f, p.Mu(0f));
            Assert.AreEqual(0.04f, p.Mu(12.43f));
            Assert.AreEqual(0.20f, p.Mu(12.44f));
            Assert.AreEqual(0.20f, p.Mu(18f));
        }

        [Test]
        public void TaperIsLinearAndCentredOnTheBoundary()
        {
            var p = new OilPattern { TaperLength = 2f };
            Assert.AreEqual(0.04f, p.Mu(11.44f), 1e-6f);
            Assert.AreEqual(0.12f, p.Mu(12.44f), 1e-6f);
            Assert.AreEqual(0.20f, p.Mu(13.44f), 1e-6f);
        }

        [Test]
        public void LaneScaleMultipliesOnlyTheOil()
        {
            var p = new OilPattern();
            Assert.AreEqual(0.044f, p.Mu(5f, 1.1f), 1e-6f);
            Assert.AreEqual(0.20f, p.Mu(15f, 1.1f), 1e-6f);
        }

        [Test]
        public void InvalidValuesAreReported()
        {
            Assert.IsEmpty(new OilPattern().Validate());
            Assert.IsNotEmpty(new OilPattern { MuOil = -1f }.Validate());
            Assert.IsNotEmpty(new OilPattern { Restitution = 1.5f }.Validate());
        }
    }

    public class LaneFrameMathTests
    {
        [Test]
        public void RoundTripsPointsAndVectors()
        {
            Quaternion q = Quaternion.Euler(0f, 30f, 0f);
            var f = new LaneFrame(new Vector3(1f, 2f, 3f), q * Vector3.right, q * Vector3.up, q * Vector3.forward, 0.5f, 0f, 19f, 18f, 0f, 12f);
            var p = new Vector3(0.3f, 0.1f, 7f);
            Assert.Less((f.ToLanePoint(f.ToWorldPoint(p)) - p).magnitude, 1e-5f);
            Assert.Less((f.ToLaneVector(f.ToWorldVector(p)) - p).magnitude, 1e-5f);
        }

        [Test]
        public void RejectsALeftHandedBasis()
        {
            Assert.Throws<System.ArgumentException>(() =>
                new LaneFrame(Vector3.zero, Vector3.left, Vector3.up, Vector3.forward, 0.5f, 0f, 19f, 18f, 0f, 12f));
        }
    }

    public class JsonSchemaTests
    {
        [Test]
        public void NamesAreSnakeCase()
        {
            string json = SimJson.Serialize(new RunInput { RunId = 7, Release = new Release { OmegaZ = 1f, X0 = 2f } }, false);
            StringAssert.Contains("\"run_id\":7", json);
            StringAssert.Contains("\"omega_z\":1", json);
            StringAssert.Contains("\"x0\":2", json);
            string settings = SimJson.Serialize(new SimSettings(), false);
            StringAssert.Contains("\"t_max\":", settings);
            StringAssert.Contains("\"mu_oil\":", settings);
            StringAssert.Contains("\"lane_friction\":\"coulomb\"", settings);
        }

        [Test]
        public void PythonStyleInputRowParses()
        {
            const string row = "{\"run_id\": 1234, \"design_id\": 123, \"repeat_idx\": 4, " +
                               "\"release\": {\"v\": 7.8, \"x0\": 0.21, \"h0\": 0.18, \"theta\": -0.011, \"omega_z\": 22.0}, " +
                               "\"nominal\": {\"v\": 7.8, \"x0\": 0.20, \"h0\": 0.18, \"theta\": -0.010, \"omega_z\": 21.5}, " +
                               "\"deck\": {\"dx\": [0,0,0,0,0,0,0,0,0,0.001], \"dz\": null, \"mass\": [1.58,1.6,1.6,1.6,1.6,1.6,1.6,1.6,1.6,1.6]}, " +
                               "\"lane\": {\"mu_oil_scale\": 1.0}}";
            RunInput r = SimJson.Deserialize<RunInput>(row);
            Assert.AreEqual(1234, r.RunId);
            Assert.AreEqual(22f, r.Release.OmegaZ);
            Assert.AreEqual(0.001f, r.Deck.Dx[9]);
            Assert.IsNull(r.Deck.Dz);
            Assert.IsNull(SimRunner.Check(r));
        }

        [Test]
        public void UnknownFieldsAreRejected()
        {
            Assert.Throws<Newtonsoft.Json.JsonSerializationException>(() =>
                SimJson.Deserialize<RunInput>("{\"run_id\": 1, \"releese\": {}}"));
        }

        [Test]
        public void SettingsRoundTripAndValidate()
        {
            var s = new SimSettings { Dt = 0.005f };
            SimSettings back = SimJson.Deserialize<SimSettings>(SimJson.Serialize(s, true));
            Assert.AreEqual(SimJson.Serialize(s, false), SimJson.Serialize(back, false));
            Assert.IsEmpty(back.Validate());
            Assert.IsNotEmpty(new SimSettings { ResetMode = "bogus" }.Validate());
        }

        [Test]
        public void ComparableIgnoresWallTimeOnly()
        {
            var a = new RunOutput { RunId = 1, PinsDown = 3, WallMs = 10 };
            var b = new RunOutput { RunId = 1, PinsDown = 3, WallMs = 99 };
            Assert.AreEqual(SimJson.Comparable(a), SimJson.Comparable(b));
            b.PinsDown = 4;
            Assert.AreNotEqual(SimJson.Comparable(a), SimJson.Comparable(b));
            Assert.AreEqual(10, a.WallMs);
        }

        [Test]
        public void BadInputsAreCaught()
        {
            Assert.IsNotNull(SimRunner.Check(new RunInput()));
            Assert.IsNotNull(SimRunner.Check(new RunInput { Release = new Release { V = 8f, H0 = -0.1f } }));
            Assert.IsNotNull(SimRunner.Check(new RunInput { Release = new Release { V = 8f }, Deck = new DeckPerturbation { Dx = new float[3] } }));
        }
    }
}
