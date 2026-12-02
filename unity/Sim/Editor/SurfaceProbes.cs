using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;
using UnityEngine;

namespace ExeudVR.BowlingSim.EditorTools
{
    public sealed class StudyReport
    {
        public bool Pass;
        public string Text;
        public readonly Dictionary<string, double> Values = new Dictionary<string, double>();
    }

    /// <summary>
    /// WP1.6 surface probes (plan §2.4), on a clear lane (pins parked):
    ///  - friction: a no-spin slide at 3 m/s mid-zone; during the skid a = μg and α = μ m g r / I,
    ///    so μ_eff = −a/g (and μ from the spin-up as a cross-check). Also run with the prefab's own
    ///    damping (0.15 / 0.2) and with the lane surface unregistered, to test the WP1.1 anomaly (F8);
    ///  - drop: from h₀ = 0.2 m with no velocity; e = rebound / impact speed;
    ///  - seam: rolling and sliding balls across the oil line; no vertical impulse expected.
    /// </summary>
    public static class SurfaceProbes
    {
        public struct Sample
        {
            public float T, X, Y, Z, Vx, Vy, Vz, Wx, Wz, Slip;
        }

        public const float FrictionTolerance = 0.05f;

        public static StudyReport RunAndReport(SimSettings settings)
        {
            var report = new StudyReport { Pass = true };
            var sb = new StringBuilder();
            using (SimRunner runner = BowlingSimBatch.CreateRunner(settings))
            {
                LaneRig rig = runner.OpenHomeWorld(false);
                float g = -Physics.gravity.y;
                float r = rig.BallRadius;
                float k = rig.Ball.inertiaTensor.x / (rig.Ball.mass * r * r);
                bool coulombSetting = settings.Ball.LaneFriction == BallLaneFriction.Coulomb;
                sb.AppendLine("=== BowlingSim WP1.6 surface probes ===");
                sb.AppendLine("dt " + F(settings.Dt) + " s; oil " + F(settings.Oil.MuOil) + " to z = " + F(settings.Oil.OilLength) +
                              " m, dry " + F(settings.Oil.MuDry) + ", e " + F(settings.Oil.Restitution) +
                              "; ball r " + F(r) + " m, I/(m r^2) = " + F(k));
                sb.AppendLine();

                // ── Friction ──
                sb.AppendLine("1. Friction probe (no-spin slide at 3 m/s; skid-phase fit)");
                sb.AppendLine("   variant                       zone  z0     mu_set  mu_eff(v)  mu_eff(w)  err(v)   roll decel");
                void Friction(string label, string zone, float z0, float v0, float muSet, bool gate, Action<LaneRig, LaneSurface> setup = null)
                {
                    List<Sample> s = Throw(runner, new Vector3(0f, r + 0.0005f, z0), new Vector3(0f, 0f, v0), Vector3.zero, 3f, setup);
                    FitSkid(s, g, r, k, out float muV, out float muW, out float rollDecel);
                    float err = (muV - muSet) / muSet;
                    bool ok = Mathf.Abs(err) <= FrictionTolerance;
                    if (gate) report.Pass &= ok;
                    string key = label.Trim().Replace(' ', '_') + "_" + zone;
                    report.Values["mu_eff_" + key] = muV;
                    sb.AppendLine("   " + label.PadRight(30) + zone.PadRight(6) + F(z0).PadRight(7) + F(muSet).PadRight(8) +
                                  F(muV).PadRight(11) + F(muW).PadRight(11) + (err * 100f).ToString("+0.0;-0.0", CultureInfo.InvariantCulture).PadLeft(5) + "%   " +
                                  F(rollDecel) + " m/s^2" + (gate ? (ok ? "   PASS" : "   FAIL") : ""));
                }
                Friction("harness (damping 0 / 0.005)", "oil", 2f, 3f, settings.Oil.MuOil, true);
                Friction("harness (damping 0 / 0.005)", "dry", 13.5f, 3f, settings.Oil.MuDry, true);
                Action<LaneRig, LaneSurface> otherFriction = (w, sf) => sf.ZeroWatchedFriction = !coulombSetting;
                string otherModel = coulombSetting ? "physx patch friction" : "coulomb friction";
                Friction(otherModel, "oil", 2f, 3f, settings.Oil.MuOil, false, otherFriction);
                Friction(otherModel, "dry", 13.5f, 3f, settings.Oil.MuDry, false, otherFriction);

                // Hypothesis checks for F8: the prefab's damping, and no surface modification.
                Action<LaneRig, LaneSurface> prefabDamping = (w, sf) => { w.Ball.linearDamping = 0.15f; w.Ball.angularDamping = 0.2f; };
                Friction("prefab damping (0.15 / 0.2)", "oil", 2f, 3f, settings.Oil.MuOil, false, prefabDamping);
                Friction("prefab damping (0.15 / 0.2)", "dry", 13.5f, 3f, settings.Oil.MuDry, false, prefabDamping);
                List<Sample> fast = Throw(runner, new Vector3(0f, r + 0.0005f, 0.5f), new Vector3(0f, 0f, 8f), Vector3.zero, 1.2f, prefabDamping);
                float aFast = -Slope(fast, 0.1f, 1.1f, x => x.Vz);
                sb.AppendLine("   prefab damping, 8 m/s on oil: decel " + F(aFast) + " m/s^2 (WP1.1 spike saw 1.0-1.4; mu g alone = " +
                              F(settings.Oil.MuOil * g) + ")");
                report.Values["prefab_damping_decel_8ms"] = aFast;

                Friction("no contact modification", "oil", 2f, 3f, settings.Oil.MuOil, false, (w, sf) => sf.Dispose());
                sb.AppendLine("   (unmodified lane contacts fall back to the material combine: ball 0.12 vs PhysX default 0.6, Minimum)");
                sb.AppendLine();

                // ── Drop ──
                sb.AppendLine("2. Drop probe (h0 = 0.2 m, no velocity)");
                float vImpact = Mathf.Sqrt(2f * g * 0.2f);
                foreach (float z0 in new[] { 5f, 14f })
                {
                    List<Sample> s = Throw(runner, new Vector3(0f, r + 0.2f, z0), Vector3.zero, Vector3.zero, 1.0f);
                    Drop(s, r, out float vIn, out float vOut, out float hop, out int rebounds, out float gapAtBounce, out float residual);
                    float e = vOut / vImpact;
                    bool ok = Mathf.Abs(e - settings.Oil.Restitution) <= 0.25f * settings.Oil.Restitution && rebounds == 1;
                    report.Values["drop_gap_mm_z" + F(z0)] = gapAtBounce * 1000f;
                    report.Pass &= ok;
                    report.Values["drop_e_z" + F(z0)] = e;
                    sb.AppendLine("   z0 " + F(z0) + ": impact " + F(vImpact) + " m/s (analytic; last pre-impact step " + F(-vIn) +
                                  "), rebound " + F(vOut) + " m/s, e = " + F(e) + " (set " + F(settings.Oil.Restitution) +
                                  "), apex " + F(hop * 1000f) + " mm, rebounds " + rebounds + (ok ? "   PASS" : "   FAIL"));
                    sb.AppendLine("        bounce applied with the underside " + F(gapAtBounce * 1000f) + " mm above the lane (speculative contact; <= v dt = " +
                                  F(vImpact * settings.Dt * 1000f) + " mm); hop above that point " + F((hop - gapAtBounce) * 1000f) +
                                  " mm; largest later upward speed " + F(residual) + " m/s (below the " + F(TrialObserver.ReboundSpeed) + " m/s rebound threshold = no hop)");
                }
                sb.AppendLine();

                // ── Seam ──
                sb.AppendLine("3. Seam check (crossing z = " + F(settings.Oil.OilLength) + " m)");
                foreach (bool rolling in new[] { true, false })
                {
                    Vector3 v = new Vector3(0f, 0f, 5f);
                    Vector3 w = rolling ? ReleaseKinematics.RollingAngularVelocity(v, r) : Vector3.zero;
                    List<Sample> s = Throw(runner, new Vector3(0f, r + 0.0005f, settings.Oil.OilLength - 2.5f), v, w, 1.0f);
                    Seam(s, r, settings.Oil.OilLength, out float maxVy, out float maxDy, out float dvz);
                    bool ok = maxVy < 0.01f && maxDy < 0.0005f;
                    report.Pass &= ok;
                    report.Values["seam_max_vy_" + (rolling ? "rolling" : "sliding")] = maxVy;
                    sb.AppendLine("   " + (rolling ? "rolling" : "sliding") + " at 5 m/s: max |vy| " + F(maxVy) + " m/s, max |y - r| " +
                                  F(maxDy * 1000f) + " mm within ±1 m of the line; vz change across ±0.5 m " + F(dvz) +
                                  " m/s" + (ok ? "   PASS" : "   FAIL"));
                }
                sb.AppendLine();
                // ── Friction direction ──
                sb.AppendLine("4. Friction direction (oil, 3 m/s forward slide plus lateral slip; first 0.3 s)");
                sb.AppendLine("   Coulomb (isotropic) friction opposes the slip vector: a = mu g u/|u|. A per-axis clamp gives mu g on each axis.");
                foreach (bool coulomb in new[] { false, true })
                foreach (var c in new[] { (0.3f, 0f), (0f, 10f), (0f, 30f), (0.3f, -10f) })
                {
                    Vector3 v = new Vector3(c.Item1, 0f, 3f), w = new Vector3(0f, 0f, c.Item2);
                    List<Sample> s = Throw(runner, new Vector3(0f, r + 0.0005f, 2f), v, w, 0.4f, (wr, sf) => sf.ZeroWatchedFriction = coulomb);
                    float ax = -Slope(s, 0.05f, 0.3f, x => x.Vx), az = -Slope(s, 0.05f, 0.3f, x => x.Vz);
                    Vector2 u = ReleaseKinematics.PlanarSlip(v, w, r);
                    float mug = settings.Oil.MuOil * g;
                    Vector2 iso = mug * u.normalized;
                    float ratio = Mathf.Abs(iso.x) > 1e-4f ? ax / iso.x : float.NaN;
                    string model = coulomb ? "coulomb" : "physx  ";
                    report.Values["friction_dir_ratio_" + model.Trim() + "_vx" + F(c.Item1) + "_w" + F(c.Item2)] = ratio;
                    if (coulomb) { bool ok = Mathf.Abs(ratio - 1f) < 0.05f; report.Pass &= ok; model += ok ? " PASS" : " FAIL"; }
                    sb.AppendLine("   " + model + " v_x " + F(c.Item1) + ", w_z " + F(c.Item2) + ": slip (" + F(u.x) + ", " + F(u.y) + ") -> decel (x, z) measured (" +
                                  F(ax) + ", " + F(az) + "), Coulomb (" + F(iso.x) + ", " + F(iso.y) + "), per-axis (" +
                                  F(Mathf.Sign(u.x) * mug) + ", " + F(mug) + "); lateral ratio measured/Coulomb " + F(ratio));
                }
                sb.AppendLine();
                sb.AppendLine("Overall: " + (report.Pass ? "PASS" : "FAIL") + "   (ball-lane friction model in use: " + settings.Ball.LaneFriction + ")");
            }
            report.Text = sb.ToString();
            EditorEnv.WriteReport("BowlingSimProbes_dt" + F(settings.Dt) + ".txt", report.Text);
            return report;
        }

        /// <summary>
        /// In a fresh clear world (pins parked), puts the ball at a lane-frame state and records every
        /// step for <paramref name="seconds"/>. <paramref name="setup"/> may adjust the world first.
        /// </summary>
        public static List<Sample> Throw(SimRunner runner, Vector3 lanePos, Vector3 laneVel, Vector3 laneOmega, float seconds,
                                         Action<LaneRig, LaneSurface> setup = null)
        {
            LaneRig rig = runner.OpenHomeWorld(false);
            setup?.Invoke(rig, runner.Surface);
            LaneFrame f = rig.Frame;
            rig.ReleaseBall(ReleaseKinematics.ToWorld(new BodyState { Position = lanePos, LinearVelocity = laneVel, AngularVelocity = laneOmega }, f));
            var samples = new List<Sample>();
            float dt = runner.Settings.Dt;
            int steps = Mathf.CeilToInt(seconds / dt);
            for (int i = 1; i <= steps; i++)
            {
                runner.StepPhysics();
                BodyState s = ReleaseKinematics.ToLane(new BodyState
                {
                    Position = rig.Ball.position, LinearVelocity = rig.Ball.linearVelocity, AngularVelocity = rig.Ball.angularVelocity,
                }, f);
                samples.Add(new Sample
                {
                    T = i * dt, X = s.Position.x, Y = s.Position.y, Z = s.Position.z,
                    Vx = s.LinearVelocity.x, Vy = s.LinearVelocity.y, Vz = s.LinearVelocity.z,
                    Wx = s.AngularVelocity.x, Wz = s.AngularVelocity.z,
                    Slip = ReleaseKinematics.PlanarSlip(s.LinearVelocity, s.AngularVelocity, rig.BallRadius).magnitude,
                });
                if (s.Position.z > f.LaneEndZ - 0.3f) break;
            }
            rig.ParkBall();
            return samples;
        }

        /// <summary>
        /// Skid window: from 0.05 s until the slip has fallen to half its starting value.
        /// μ from the linear deceleration and from the spin-up; then the deceleration over the
        /// 0.5 s after rolling begins (should be ~0: no rolling resistance in PhysX).
        /// </summary>
        public static void FitSkid(List<Sample> s, float g, float r, float k, out float muV, out float muW, out float rollDecel)
        {
            float slip0 = s.Count > 5 ? s[5].Slip : 0f;
            float t0 = 0.05f, t1 = t0;
            float tRoll = -1f;
            foreach (Sample x in s)
            {
                if (x.Slip > 0.5f * slip0) t1 = x.T;
                if (tRoll < 0f && x.Slip < 0.02f) tRoll = x.T;
            }
            muV = -Slope(s, t0, t1, x => x.Vz) / g;
            muW = Slope(s, t0, t1, x => x.Wx) * r * k / g;
            rollDecel = tRoll > 0f ? -Slope(s, tRoll + 0.05f, tRoll + 0.55f, x => x.Vz) : float.NaN;
        }

        public static void Drop(List<Sample> s, float r, out float vIn, out float vOut, out float hop, out int rebounds,
                                out float gapAtBounce, out float residual)
        {
            vIn = 0f; vOut = 0f; hop = 0f; rebounds = 0; gapAtBounce = float.NaN; residual = 0f;
            int impact = -1;
            for (int i = 1; i < s.Count; i++)
                if (s[i].Vy > s[i - 1].Vy + 0.01f) { impact = i; vIn = s[i - 1].Vy; gapAtBounce = s[i - 1].Y - r; break; }
            if (impact < 0) return;
            bool rising = false, firstFall = false;
            for (int i = impact; i < s.Count; i++)
            {
                if (!firstFall) { vOut = Mathf.Max(vOut, s[i].Vy); hop = Mathf.Max(hop, s[i].Y - r); }
                if (s[i].Vy < 0f) firstFall = true;
                else if (firstFall && i > 0 && s[i - 1].Vy < 0f) residual = Mathf.Max(residual, s[i].Vy);
                if (firstFall && s[i].Vy > 0f) residual = Mathf.Max(residual, s[i].Vy);
                if (!rising && s[i].Vy > TrialObserver.ReboundSpeed) { rising = true; rebounds++; }
                else if (rising && s[i].Vy <= 0f) rising = false;
            }
        }

        public static void Seam(List<Sample> s, float r, float zLine, out float maxVy, out float maxDy, out float dvz)
        {
            maxVy = 0f; maxDy = 0f;
            float vBefore = float.NaN, vAfter = float.NaN;
            foreach (Sample x in s)
            {
                if (Mathf.Abs(x.Z - zLine) <= 1f)
                {
                    maxVy = Mathf.Max(maxVy, Mathf.Abs(x.Vy));
                    maxDy = Mathf.Max(maxDy, Mathf.Abs(x.Y - r));
                }
                if (x.Z <= zLine - 0.5f) vBefore = x.Vz;
                if (float.IsNaN(vAfter) && x.Z >= zLine + 0.5f) vAfter = x.Vz;
            }
            dvz = vAfter - vBefore;
        }

        /// <summary>Least-squares slope of <paramref name="y"/> against t over [t0, t1].</summary>
        public static float Slope(List<Sample> s, float t0, float t1, Func<Sample, float> y)
        {
            double n = 0, st = 0, sy = 0, stt = 0, sty = 0;
            foreach (Sample x in s)
            {
                if (x.T < t0 || x.T > t1) continue;
                double v = y(x);
                n++; st += x.T; sy += v; stt += x.T * x.T; sty += x.T * v;
            }
            double d = n * stt - st * st;
            return n < 3 || Math.Abs(d) < 1e-12 ? float.NaN : (float)((n * sty - st * sy) / d);
        }

        public static string F(float v) => float.IsNaN(v) ? "n/a" : v.ToString("0.####", CultureInfo.InvariantCulture);
    }
}
