using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using UnityEditor;
using UnityEngine;
using Debug = UnityEngine.Debug;

namespace ExeudVR.BowlingSim.EditorTools
{
    /// <summary>
    /// Dataset runs, shared by the menu and the command line (plan §2.7).
    ///
    /// A dataset directory holds <c>sim_settings.json</c> and <c>inputs.jsonl</c>; the run writes
    /// <c>outputs.jsonl</c> and <c>manifest.json</c>. Datasets are immutable: an existing outputs
    /// file is never overwritten unless asked. A different outputs file name (e.g. for a
    /// comparison run) writes its manifest as <c>&lt;name&gt;.manifest.json</c>.
    ///
    /// Command line (Editor closed):
    ///   Unity.exe -batchmode -nographics -projectPath … -executeMethod
    ///     ExeudVR.BowlingSim.EditorTools.BowlingSimBatch.Run -simData &lt;dir&gt;
    ///     [-simOutputs outputs_b.jsonl] [-simOverwrite]
    /// Other entry points: WriteDefaultSettings, Probes, Sanity, Audit (reports go to Logs/).
    /// </summary>
    public static class BowlingSimBatch
    {
        public const string SettingsFile = "sim_settings.json";
        public const string InputsFile = "inputs.jsonl";
        public const string OutputsFile = "outputs.jsonl";

        /// <summary>Opens the settings' scene and builds a runner with the Editor-verified globals.</summary>
        public static SimRunner CreateRunner(SimSettings settings, bool allowMismatch = false, ISimSpace space = null)
        {
            if (Application.isPlaying) throw new InvalidOperationException("The harness runs in edit mode only.");
            if (!EditorEnv.OpenScene(settings.Scene)) throw new OperationCanceledException("Scene change cancelled.");
            return new SimRunner(SimRunner.FindLane(settings.LanePath), settings, space ?? new PreviewSpace(),
                                 EditorEnv.CaptureGlobals(), allowMismatch);
        }

        public static Manifest RunDataset(string dir, string outputsName, bool overwrite, string invocation)
        {
            dir = Path.GetFullPath(dir);
            string settingsPath = Path.Combine(dir, SettingsFile);
            string inputsPath = Path.Combine(dir, InputsFile);
            string outputsPath = Path.Combine(dir, outputsName ?? OutputsFile);
            string manifestPath = (outputsName == null || outputsName == OutputsFile)
                ? Path.Combine(dir, "manifest.json")
                : Path.Combine(dir, Path.GetFileNameWithoutExtension(outputsName) + ".manifest.json");
            if (!File.Exists(settingsPath) || !File.Exists(inputsPath))
                throw new FileNotFoundException("Dataset needs " + SettingsFile + " and " + InputsFile + " in " + dir);
            if (File.Exists(outputsPath) && !overwrite)
                throw new IOException(outputsPath + " exists; datasets are immutable (pass -simOverwrite to replace).");

            SimSettings settings = SimJson.ReadFile<SimSettings>(settingsPath);
            List<RunInput> inputs = SimJson.ReadLines<RunInput>(inputsPath);
            var manifest = new Manifest
            {
                DatasetId = Path.GetFileName(dir),
                CreatedUtc = DateTime.UtcNow.ToString("o"),
                Invocation = invocation,
                SettingsSha256 = SimJson.Sha256File(settingsPath),
                InputsSha256 = SimJson.Sha256File(inputsPath),
                OutputsFile = Path.GetFileName(outputsPath),
            };
            EditorEnv.FillProvenance(manifest, settings.Scene);

            var total = Stopwatch.StartNew();
            List<RunOutput> outputs;
            using (SimRunner runner = CreateRunner(settings))
            {
                manifest.ResetMode = settings.ResetMode;
                manifest.Statics = runner.Source.StaticPaths();
                manifest.LaneFrame = runner.Frame.ToRecord();
                manifest.RackSettle = runner.SettleRecord;
                manifest.Ball = runner.BallRecord;
                manifest.Pin = runner.PinRecord;
                manifest.Globals = runner.Globals;
                manifest.GlobalProblems = runner.GlobalProblems;
                manifest.MaterialProblems = runner.Source.MaterialProblems;

                bool interactive = !Application.isBatchMode;
                try
                {
                    outputs = runner.RunAll(inputs, (i, n) =>
                    {
                        if (i % 50 == 0 && Application.isBatchMode) Debug.Log("[BowlingSim] " + i + "/" + n);
                        return !interactive || !EditorUtility.DisplayCancelableProgressBar(
                            "BowlingSim", "Trial " + (i + 1) + " / " + n, (float)i / n);
                    });
                }
                finally
                {
                    if (interactive) EditorUtility.ClearProgressBar();
                }
            }
            total.Stop();
            if (outputs.Count < inputs.Count) throw new OperationCanceledException("Run cancelled after " + outputs.Count + " trials; nothing written.");

            SimJson.WriteLines(outputsPath, outputs);
            ManifestCounts c = manifest.Counts;
            c.Inputs = inputs.Count;
            c.Outputs = outputs.Count;
            double wall = 0;
            foreach (RunOutput o in outputs)
            {
                if (o.Error != null) c.Errors++;
                if (o.Timeout) c.Timeouts++;
                if (o.CounterDisagree) c.CounterDisagree++;
                if (o.Gutter) c.Gutters++;
                if (o.Strike) c.Strikes++;
                if (o.EntryExtrapolated) c.EntryExtrapolated++;
                wall += o.WallMs;
            }
            manifest.TotalWallS = total.Elapsed.TotalSeconds;
            manifest.MeanWallMs = outputs.Count > 0 ? wall / outputs.Count : 0;
            manifest.OutputsSha256 = SimJson.Sha256File(outputsPath);
            manifest.FinishedUtc = DateTime.UtcNow.ToString("o");
            SimJson.WriteFile(manifestPath, manifest);
            Debug.Log("[BowlingSim] Dataset '" + manifest.DatasetId + "': " + c.Outputs + " trials in " +
                      manifest.TotalWallS.ToString("0.0") + " s (" + manifest.MeanWallMs.ToString("0.0") + " ms/trial), " +
                      c.Errors + " errors, " + c.Timeouts + " timeouts → " + outputsPath);
            return manifest;
        }

        // ── Command-line entry points ───────────────────────────────────────

        public static void Run() => Exit(() =>
        {
            string dir = EditorEnv.Arg("-simData") ?? throw new ArgumentException("-simData <dir> is required.");
            Manifest m = RunDataset(dir, EditorEnv.Arg("-simOutputs"), EditorEnv.Flag("-simOverwrite"), "batch");
            return m.Counts.Errors == 0;
        });

        /// <summary>Writes the default settings to -simData/sim_settings.json (or prints the path it would use).</summary>
        public static void WriteDefaultSettings() => Exit(() =>
        {
            string dir = EditorEnv.Arg("-simData") ?? throw new ArgumentException("-simData <dir> is required.");
            Directory.CreateDirectory(dir);
            string path = Path.Combine(dir, SettingsFile);
            if (File.Exists(path) && !EditorEnv.Flag("-simOverwrite")) throw new IOException(path + " exists.");
            SimJson.WriteFile(path, new SimSettings());
            Debug.Log("[BowlingSim] Wrote " + Path.GetFullPath(path));
            return true;
        });

        public static void Probes() => Exit(() => SurfaceProbes.RunAndReport(StudySettings()).Pass);
        public static void Sanity() => Exit(() => SanityScenarios.RunAndReport(StudySettings()).Pass);
        public static void Audit() => Exit(() => DeterminismAudit.RunAndReport(StudySettings()).Pass);

        /// <summary>Default settings, or -simSettings &lt;file&gt;, with an optional -simDt override.</summary>
        public static SimSettings StudySettings()
        {
            string file = EditorEnv.Arg("-simSettings");
            SimSettings s = file != null ? SimJson.ReadFile<SimSettings>(file) : new SimSettings();
            string dt = EditorEnv.Arg("-simDt");
            if (dt != null) s.Dt = float.Parse(dt, System.Globalization.CultureInfo.InvariantCulture);
            return s;
        }

        private static void Exit(Func<bool> body)
        {
            int code;
            try
            {
                code = body() ? 0 : 2;
            }
            catch (Exception e)
            {
                Debug.LogError("[BowlingSim] " + e);
                code = 1;
            }
            if (Application.isBatchMode) EditorApplication.Exit(code);
        }
    }
}
