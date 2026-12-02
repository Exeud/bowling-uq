using System.Collections.Generic;
using System.Globalization;
using System.Text;
using UnityEngine;

namespace ExeudVR.BowlingSim.EditorTools
{
    /// <summary>
    /// WP1.7 sanity scenarios: pin counting on a settled rack (and with each pin laid flat in
    /// turn), then a set of named throws — straight, hook sweep, maximum hook, side exit, pocket
    /// (found by bisection on x₀) and the landing check at h₀ = 0.1 and 0.2 m.
    /// </summary>
    public static class SanityScenarios
    {
        public const float PocketX = 0.064f;   // right-hand 1-3 pocket, m right of the head-pin centre

        public static StudyReport RunAndReport(SimSettings settings)
        {
            var report = new StudyReport { Pass = true };
            var sb = new StringBuilder();
            using (SimRunner runner = BowlingSimBatch.CreateRunner(settings))
            {
                LaneRig rig = runner.OpenHomeWorld(true);
                LaneFrame f = rig.Frame;
                sb.AppendLine("=== BowlingSim WP1.7 sanity scenarios ===");
                sb.AppendLine("dt " + F(settings.Dt) + " s, reset " + settings.ResetMode + "; lane half-width " + F(f.HalfWidth) +
                              " m, head pin z " + F(f.HeadPinZ) + " m, lane end z " + F(f.LaneEndZ) + " m, side limit |x| >= " +
                              F(runner.Observer.SideLimit) + " m");
                RackSettleRecord rs = runner.SettleRecord;
                sb.AppendLine("rack settle: " + rs.Steps + " steps, max drop " + F(rs.MaxDrop * 1000f) + " mm, max shift " +
                              F(rs.MaxPlanarShift * 1000f) + " mm, max tilt " + F(rs.MaxTilt * Mathf.Rad2Deg) + " deg, asleep " + rs.Asleep + "/10");
                sb.AppendLine();

                // ── Pin counting ──
                sb.AppendLine("1. Pin counter");
                PinCount c0 = PinCounter.Count(rig);
                bool rackOk = c0.Down == 0 && c0.DownTilt == 0;
                sb.AppendLine("   settled rack: down " + c0.Down + " (tilt test " + c0.DownTilt + ")" + Verdict(rackOk));
                report.Pass &= rackOk;
                var flatFails = new List<int>();
                foreach (SimPin pin in rig.Pins)
                {
                    Pose3 home = runner.Source.HomePoses[pin.Number - 1];
                    LaneRig.Place(pin.Body, home.Position + f.Up * 0.1f, Quaternion.AngleAxis(90f, f.Forward) * home.Rotation);
                    Physics.SyncTransforms();
                    PinCount c = PinCounter.Count(rig);
                    int bit = 1 << (pin.Number - 1);
                    if (c.Mask != bit || c.MaskTilt != bit) flatFails.Add(pin.Number);
                    LaneRig.Place(pin.Body, home.Position, home.Rotation);
                    Physics.SyncTransforms();
                }
                bool flatOk = flatFails.Count == 0;
                sb.AppendLine("   each pin laid flat in turn: " + (flatOk ? "mask = that pin only, both tests, for all 10" :
                              "wrong mask for pins " + string.Join(",", flatFails)) + Verdict(flatOk));
                report.Pass &= flatOk;
                sb.AppendLine();

                // ── Throws ──
                sb.AppendLine("2. Throws (v m/s, x0 m, h0 m, theta deg, omega_z rad/s)");
                sb.AppendLine("   " + Header());
                RunOutput Throw(string name, float v, float x0, float h0, float thetaDeg, float omega)
                {
                    RunOutput o = runner.Run(Input(v, x0, h0, thetaDeg, omega));
                    sb.AppendLine("   " + Row(name, v, x0, h0, thetaDeg, omega, o));
                    return o;
                }

                RunOutput straight = Throw("straight", 8f, 0f, 0.15f, 0f, 0f);
                bool straightOk = straight.EntryX.HasValue && Mathf.Abs(straight.EntryX.Value) < 0.01f && straight.PinsDown > 0 && !straight.Timeout;
                report.Pass &= straightOk;

                foreach (float w in new[] { 5f, 10f, 15f, 20f, 25f, 30f }) Throw("hook w=" + F(w), 8f, 0.15f, 0.15f, 0f, w);
                Throw("max hook", 8f, 0.4f, 0.15f, 0f, 30f);
                Throw("slow hook", 6f, 0.3f, 0.15f, 0f, 20f);

                RunOutput side = Throw("side exit", 8f, 0.4f, 0.15f, 3f, 0f);
                float vx = 8f * Mathf.Sin(3f * Mathf.Deg2Rad);
                float over = side.ExitX.HasValue ? Mathf.Abs(side.ExitX.Value) - runner.Observer.SideLimit : float.NaN;
                bool sideOk = side.ExitReason == "side" && side.Gutter && over >= 0f && over <= 2f * vx * settings.Dt;
                report.Pass &= sideOk;

                // Pocket: bisection on x0 for entry_x = PocketX at a moderate hook.
                const float pocketOmega = 10f;
                float lo = -0.4f, hi = 0.4f;
                RunOutput pocket = null;
                float pocketX0 = 0f;
                for (int i = 0; i < 12; i++)
                {
                    pocketX0 = 0.5f * (lo + hi);
                    pocket = runner.Run(Input(8f, pocketX0, 0.15f, 0f, pocketOmega));
                    float ex = pocket.EntryX ?? (pocket.ExitX ?? 0f);
                    if (ex < PocketX) lo = pocketX0; else hi = pocketX0;
                }
                sb.AppendLine("   " + Row("pocket", 8f, pocketX0, 0.15f, 0f, pocketOmega, pocket));

                // Landing check.
                var landing = new List<RunOutput>();
                foreach (float h in new[] { 0.1f, 0.2f }) landing.Add(Throw("landing h0=" + F(h), 8f, 0f, h, 0f, 0f));
                sb.AppendLine();

                sb.AppendLine("3. Checks");
                sb.AppendLine("   straight: entry_x " + F(straight.EntryX) + " m, pins down " + straight.PinsDown + Verdict(straightOk));
                sb.AppendLine("   side exit at |x| = " + F(side.ExitX.HasValue ? Mathf.Abs(side.ExitX.Value) : float.NaN) + " m (limit " +
                              F(runner.Observer.SideLimit) + ", overshoot " + F(over * 1000f) + " mm <= v_x dt), gutter " + side.Gutter + Verdict(sideOk));
                foreach (RunOutput o in landing)
                {
                    float vin = -(o.LandingVyIn ?? 0f), vout = o.LandingVyOut ?? 0f;
                    bool ok = o.Rebounds == 1 && vout > 0f;
                    report.Pass &= ok;
                    sb.AppendLine("   landing: z " + F(o.LandingZ) + " m, vy in " + F(vin) + " m/s (last step), out " + F(vout) +
                                  " m/s, apex " + F((o.HopMax ?? 0f) * 1000f) + " mm, rebounds " + o.Rebounds + Verdict(ok));
                }
                RunOutput again = runner.Run(Input(8f, 0f, 0.15f, 0f, 0f));
                bool repeatOk = SimJson.Comparable(again) == SimJson.Comparable(straight);
                report.Pass &= repeatOk;
                sb.AppendLine("   straight re-run bit-identical (state hash " + again.StateHash + ")" + Verdict(repeatOk));
                sb.AppendLine();
                sb.AppendLine("Overall: " + (report.Pass ? "PASS" : "FAIL"));
                sb.AppendLine();
                sb.AppendLine("Columns: landing z; skid end z; breakpoint (z, x); |slip| at the oil line; entry x and angle at the head-pin plane");
                sb.AppendLine("(* = extrapolated from the last pre-contact state); first pin contact z; pins down and which; exit; settle time.");
            }
            report.Text = sb.ToString();
            EditorEnv.WriteReport("BowlingSimSanity_dt" + F(settings.Dt) + ".txt", report.Text);
            return report;
        }

        public static RunInput Input(float v, float x0, float h0, float thetaDeg, float omega) => new RunInput
        {
            Release = new Release { V = v, X0 = x0, H0 = h0, Theta = thetaDeg * Mathf.Deg2Rad, OmegaZ = omega },
        };

        private static string Header() =>
            "scenario".PadRight(15) + "v    x0     h0    th   w    | land  skid   break(z,x)     slipOil  entry x, deg     contact  down  pins          exit        t     ms";

        private static string Row(string name, float v, float x0, float h0, float th, float w, RunOutput o)
        {
            if (o.Error != null) return name.PadRight(15) + "ERROR " + o.Error;
            string pins = "";
            for (int n = 1; n <= 10; n++) if ((o.PinMask & (1 << (n - 1))) != 0) pins += (pins.Length > 0 ? "," : "") + n;
            string entry = o.EntryX.HasValue ? F(o.EntryX) + ", " + F(o.EntryAngle * Mathf.Rad2Deg) + (o.EntryExtrapolated ? "*" : "") : "-";
            return name.PadRight(15) + F(v).PadRight(5) + F(x0).PadRight(7) + F(h0).PadRight(6) + F(th).PadRight(5) + F(w).PadRight(5) + "| " +
                   F(o.LandingZ).PadRight(6) + F(o.SkidEndZ).PadRight(7) + ("(" + F(o.BreakpointZ) + ", " + F(o.BreakpointX) + ")").PadRight(15) +
                   F(o.OilExitSlip).PadRight(9) + entry.PadRight(17) + F(o.FirstPinContactZ).PadRight(9) + o.PinsDown.ToString().PadRight(6) +
                   (pins.Length > 0 ? pins : "-").PadRight(14) + (o.ExitReason + (o.ExitZ.HasValue ? "@" + F(o.ExitZ) : "")).PadRight(12) +
                   F(o.TSettle).PadRight(6) + o.WallMs.ToString("0", CultureInfo.InvariantCulture) + (o.Timeout ? " TIMEOUT awake " + Pins(o.AwakeMask) : "") +
                   (o.CounterDisagree ? " DISAGREE" : "");
        }

        private static string Pins(int mask)
        {
            string s = "";
            for (int n = 1; n <= 10; n++) if ((mask & (1 << (n - 1))) != 0) s += (s.Length > 0 ? "," : "") + n;
            return s.Length > 0 ? s : "-";
        }

        private static string Verdict(bool ok) => ok ? "   PASS" : "   FAIL";
        private static string F(float v) => SurfaceProbes.F(v);
        private static string F(float? v) => v.HasValue ? SurfaceProbes.F((float)System.Math.Round(v.Value, 3)) : "-";
    }
}
