using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text;
using Newtonsoft.Json.Linq;
using UnityEngine;

namespace ExeudVR.BowlingSim.EditorTools
{
    /// <summary>
    /// WP1.11 determinism audit and timing. The same 20 inputs (noise "none") are run 5 times,
    /// forwards and once reversed, under (a) teleport reset and (b) re-instantiation. The
    /// reference is a fresh runner per trial (new rack, settle, everything), which no history can
    /// reach. Every comparison is on the full output row except wall time, including the
    /// bit-level state hash. Timing: ms per trial and steps per trial at each Δt.
    /// </summary>
    public static class DeterminismAudit
    {
        public const int Inputs = 20, Passes = 5, FreshReferences = 6;
        public static readonly float[] TimingDts = { 0.02f, 0.01f, 0.005f, 0.0025f };

        /// <summary>A fixed, spread-out set of releases (Kronecker sequence; no RNG).</summary>
        public static List<RunInput> AuditInputs(int n)
        {
            var list = new List<RunInput>();
            double[] a = { 0.6180339887, 0.4142135624, 0.7320508076, 0.2360679775, 0.6457513111 };
            for (int i = 0; i < n; i++)
            {
                double Frac(int k) => (0.5 + (i + 1) * a[k]) % 1.0;
                list.Add(new RunInput
                {
                    RunId = i,
                    DesignId = i,
                    Release = new Release
                    {
                        V = (float)(6 + 4 * Frac(0)),
                        X0 = (float)(-0.3 + 0.6 * Frac(1)),
                        H0 = (float)(0.1 + 0.1 * Frac(2)),
                        Theta = (float)((-2 + 4 * Frac(3)) * Math.PI / 180),
                        OmegaZ = (float)(20 * Frac(4)),
                    },
                });
            }
            return list;
        }

        public static StudyReport RunAndReport(SimSettings baseSettings)
        {
            var report = new StudyReport();
            var sb = new StringBuilder();
            List<RunInput> inputs = AuditInputs(Inputs);
            sb.AppendLine("=== BowlingSim WP1.11 determinism audit ===");
            sb.AppendLine(Inputs + " inputs x " + Passes + " passes (+1 reversed); dt " + F(baseSettings.Dt) + " s; reference = fresh runner per trial (first " + FreshReferences + " inputs)");
            sb.AppendLine();

            // Reference: a brand-new runner for each trial.
            var reference = new Dictionary<long, string>();
            for (int i = 0; i < FreshReferences; i++)
            {
                using SimRunner fresh = BowlingSimBatch.CreateRunner(baseSettings.Clone());
                reference[inputs[i].RunId] = SimJson.Comparable(fresh.Run(inputs[i]));
            }
            // A second fresh run of input 0, to check the reference itself.
            string reference0Again;
            using (SimRunner fresh = BowlingSimBatch.CreateRunner(baseSettings.Clone()))
                reference0Again = SimJson.Comparable(fresh.Run(inputs[0]));
            bool referenceStable = reference0Again == reference[inputs[0].RunId];
            sb.AppendLine("reference reproducible (fresh runner, input 0 twice): " + referenceStable);

            var firstPass = new Dictionary<string, Dictionary<long, string>>();
            bool chosenOk = false;
            foreach (string mode in new[] { ResetModes.FreshScene, ResetModes.Teleport })
            {
                SimSettings s = baseSettings.Clone();
                s.ResetMode = mode;
                var runs = new List<Dictionary<long, string>>();
                double ms = 0; int trials = 0;
                using (SimRunner runner = BowlingSimBatch.CreateRunner(s))
                {
                    for (int p = 0; p <= Passes; p++)
                    {
                        IEnumerable<RunInput> order = p < Passes ? inputs : Enumerable.Reverse(inputs);
                        var pass = new Dictionary<long, string>();
                        foreach (RunInput input in order)
                        {
                            RunOutput o = runner.Run(input);
                            ms += o.WallMs; trials++;
                            pass[input.RunId] = SimJson.Comparable(o);
                        }
                        runs.Add(pass);
                    }
                }
                firstPass[mode] = runs[0];

                int identicalAcrossPasses = 0;
                var diffs = new List<string>();
                foreach (RunInput input in inputs)
                {
                    bool same = runs.All(r => r[input.RunId] == runs[0][input.RunId]);
                    if (same) identicalAcrossPasses++;
                    else if (diffs.Count < 5)
                    {
                        int p = runs.FindIndex(r => r[input.RunId] != runs[0][input.RunId]);
                        diffs.Add("run " + input.RunId + " pass 1 vs " + (p + 1) + ": " + Diff(runs[0][input.RunId], runs[p][input.RunId]));
                    }
                }
                int matchRef = 0, refCount = 0;
                var refDiffs = new List<string>();
                foreach (KeyValuePair<long, string> kv in reference)
                {
                    refCount++;
                    if (runs[0][kv.Key] == kv.Value) matchRef++;
                    else if (refDiffs.Count < 3) refDiffs.Add("run " + kv.Key + ": " + Diff(kv.Value, runs[0][kv.Key]));
                }
                // The very first trial after construction sees the same history as the reference.
                bool ok = identicalAcrossPasses == inputs.Count && matchRef == refCount;
                if (mode == baseSettings.ResetMode) chosenOk = ok;
                report.Values["identical_" + mode] = identicalAcrossPasses;
                report.Values["match_reference_" + mode] = matchRef;
                report.Values["ms_" + mode] = ms / trials;

                sb.AppendLine();
                sb.AppendLine("(" + (mode == ResetModes.Teleport ? "a" : "b") + ") reset = " + mode + "   " + (ok ? "DETERMINISTIC" : "NOT DETERMINISTIC"));
                sb.AppendLine("   identical across " + (Passes + 1) + " passes (incl. reversed order): " + identicalAcrossPasses + "/" + inputs.Count);
                foreach (string d in diffs) sb.AppendLine("     " + d);
                sb.AppendLine("   pass 1 matches the fresh-runner reference: " + matchRef + "/" + refCount);
                foreach (string d in refDiffs) sb.AppendLine("     " + d);
                sb.AppendLine("   mean wall time " + (ms / trials).ToString("0.0", CultureInfo.InvariantCulture) + " ms/trial");
            }
            int cross = inputs.Count(i => firstPass[ResetModes.Teleport][i.RunId] == firstPass[ResetModes.FreshScene][i.RunId]);
            sb.AppendLine();
            sb.AppendLine("teleport pass 1 == fresh_scene pass 1: " + cross + "/" + inputs.Count);

            // Timing per Δt.
            sb.AppendLine();
            sb.AppendLine("Timing (" + baseSettings.ResetMode + " reset, same " + Inputs + " inputs, one pass):");
            sb.AppendLine("   dt       ms/trial   steps/trial   us/step   sim s/trial   travel/step at 8 m/s (/r)");
            foreach (float dt in TimingDts)
            {
                SimSettings s = baseSettings.Clone();
                s.Dt = dt;
                double ms = 0, steps = 0, simT = 0;
                using (SimRunner runner = BowlingSimBatch.CreateRunner(s))
                    foreach (RunInput input in inputs)
                    {
                        RunOutput o = runner.Run(input);
                        ms += o.WallMs; steps += o.Steps; simT += o.TSettle;
                    }
                ms /= inputs.Count; steps /= inputs.Count; simT /= inputs.Count;
                report.Values["ms_per_trial_dt" + F(dt)] = ms;
                sb.AppendLine("   " + F(dt).PadRight(9) + ms.ToString("0.0", CultureInfo.InvariantCulture).PadRight(11) +
                              steps.ToString("0", CultureInfo.InvariantCulture).PadRight(14) +
                              (1000 * ms / steps).ToString("0.0", CultureInfo.InvariantCulture).PadRight(10) +
                              simT.ToString("0.00", CultureInfo.InvariantCulture).PadRight(14) + F(8f * dt / (0.2159f / 2f)));
            }

            report.Pass = chosenOk && referenceStable;
            sb.AppendLine();
            sb.AppendLine("Overall (configured reset mode '" + baseSettings.ResetMode + "'): " + (report.Pass ? "PASS" : "FAIL"));
            report.Text = sb.ToString();
            EditorEnv.WriteReport("BowlingSimAudit_dt" + F(baseSettings.Dt) + ".txt", report.Text);
            return report;
        }

        /// <summary>Names of the fields that differ between two output rows, with both values.</summary>
        public static string Diff(string a, string b)
        {
            JObject ja = JObject.Parse(a), jb = JObject.Parse(b);
            var parts = new List<string>();
            foreach (JProperty p in ja.Properties())
                if (!JToken.DeepEquals(p.Value, jb[p.Name]))
                    parts.Add(p.Name + " " + p.Value.ToString(Newtonsoft.Json.Formatting.None) + " / " + jb[p.Name]?.ToString(Newtonsoft.Json.Formatting.None));
            return parts.Count == 0 ? "(identical)" : string.Join(", ", parts);
        }

        private static string F(float v) => SurfaceProbes.F(v);
    }
}
