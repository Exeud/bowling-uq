using System;
using System.Collections.Generic;
using System.IO;
using UnityEditor;
using UnityEngine;

namespace ExeudVR.BowlingSim.EditorTools
{
    /// <summary>
    /// Menu items for the BowlingSim harness (ExeudVR/BowlingSim/…). Studies write their reports
    /// to Logs/ and to the console. Nothing here saves the scene.
    /// </summary>
    public static class BowlingSimMenu
    {
        private const string Root = "ExeudVR/BowlingSim/";
        private const string SpikeLogPath = "Logs/BowlingSimSpike.txt";
        private const string LastDirKey = "ExeudVR.BowlingSim.LastDataset";

        [MenuItem(Root + "Run dataset…", false, 0)]
        public static void RunDataset()
        {
            if (!Ready()) return;
            string dir = PickDataset();
            if (dir == null) return;
            bool overwrite = false;
            if (File.Exists(Path.Combine(dir, BowlingSimBatch.OutputsFile)))
            {
                if (!EditorUtility.DisplayDialog("BowlingSim", "outputs.jsonl already exists in\n" + dir +
                        "\n\nDatasets are immutable. Replace it anyway?", "Replace", "Cancel")) return;
                overwrite = true;
            }
            Guard(() => BowlingSimBatch.RunDataset(dir, null, overwrite, "menu"));
        }

        [MenuItem(Root + "Verify dataset reproduces…", false, 1)]
        public static void VerifyDataset()
        {
            if (!Ready()) return;
            string dir = PickDataset();
            if (dir == null) return;
            string reference = Path.Combine(dir, BowlingSimBatch.OutputsFile);
            if (!File.Exists(reference))
            {
                Debug.LogError("[BowlingSim] No outputs.jsonl to verify against in " + dir);
                return;
            }
            Guard(() =>
            {
                const string check = "outputs_menu_check.jsonl";
                BowlingSimBatch.RunDataset(dir, check, true, "menu");
                string report = CompareOutputs(reference, Path.Combine(dir, check));
                EditorEnv.WriteReport("BowlingSimVerify.txt", report);
            });
        }

        [MenuItem(Root + "Write default sim_settings.json…", false, 2)]
        public static void WriteDefaults()
        {
            string dir = EditorUtility.SaveFolderPanel("Dataset folder for sim_settings.json", LastDir(), "");
            if (string.IsNullOrEmpty(dir)) return;
            string path = Path.Combine(dir, BowlingSimBatch.SettingsFile);
            if (File.Exists(path) && !EditorUtility.DisplayDialog("BowlingSim", path + " exists. Replace it?", "Replace", "Cancel")) return;
            SimJson.WriteFile(path, new SimSettings());
            Debug.Log("[BowlingSim] Wrote " + path);
        }

        [MenuItem(Root + "Surface probes (WP1.6)", false, 20)]
        public static void Probes() { if (Ready()) Guard(() => SurfaceProbes.RunAndReport(new SimSettings())); }

        [MenuItem(Root + "Sanity scenarios (WP1.7)", false, 21)]
        public static void Sanity() { if (Ready()) Guard(() => SanityScenarios.RunAndReport(new SimSettings())); }

        [MenuItem(Root + "Determinism audit + timing (WP1.11)", false, 22)]
        public static void Audit() { if (Ready()) Guard(() => DeterminismAudit.RunAndReport(new SimSettings())); }

        [MenuItem(Root + "Throw logger: add to selected lane (WP1.8)", false, 30)]
        public static void AddThrowLogger()
        {
            if (Selection.activeGameObject == null)
            {
                Debug.LogError("[BowlingSim] Select a lane root (e.g. Lane2) first.");
                return;
            }
            var observer = Selection.activeGameObject.GetComponent<ReleaseObserver>();
            if (observer == null) observer = Undo.AddComponent<ReleaseObserver>(Selection.activeGameObject);
            observer.LaneRoot = Selection.activeGameObject.transform;
            Debug.Log("[BowlingSim] ReleaseObserver on '" + Selection.activeGameObject.name + "': enter Play and throw; rows append to " + observer.OutputPath);
        }

        [MenuItem(Root + "Spike: edit-mode physics + contact modification (WP1.1)", false, 40)]
        public static void RunSpike()
        {
            if (!Ready()) return;
            string report;
            try
            {
                report = SpikeProbe.RunFull();
            }
            catch (Exception e)
            {
                Debug.LogError("[BowlingSim] Spike failed during setup:\n" + e.Message);
                return;
            }
            Debug.Log(report);
            File.WriteAllText(SpikeLogPath, report);
        }

        /// <summary>Row-by-row comparison of two outputs files, ignoring wall time.</summary>
        public static string CompareOutputs(string a, string b)
        {
            List<RunOutput> ra = SimJson.ReadLines<RunOutput>(a), rb = SimJson.ReadLines<RunOutput>(b);
            int same = 0;
            var lines = new List<string>();
            for (int i = 0; i < Math.Min(ra.Count, rb.Count); i++)
            {
                string ja = SimJson.Comparable(ra[i]), jb = SimJson.Comparable(rb[i]);
                if (ja == jb) same++;
                else if (lines.Count < 10) lines.Add("  run " + ra[i].RunId + ": " + DeterminismAudit.Diff(ja, jb));
            }
            bool ok = ra.Count == rb.Count && same == ra.Count;
            return "[BowlingSim] " + Path.GetFileName(b) + " vs " + Path.GetFileName(a) + ": " + same + "/" + ra.Count +
                   " rows identical (wall time ignored)" + (ra.Count != rb.Count ? ", row counts differ" : "") +
                   (ok ? " — REPRODUCED" : " — DIFFERENT") + (lines.Count > 0 ? "\n" + string.Join("\n", lines) : "");
        }

        private static bool Ready()
        {
            if (!EditorApplication.isPlayingOrWillChangePlaymode) return true;
            Debug.LogError("[BowlingSim] Exit play mode first.");
            return false;
        }

        private static string LastDir() => EditorPrefs.GetString(LastDirKey, Path.Combine(EditorEnv.ProjectRoot, "Tools/BowlingSim/bowling-uq/data"));

        private static string PickDataset()
        {
            string dir = EditorUtility.OpenFolderPanel("Dataset folder (sim_settings.json + inputs.jsonl)", LastDir(), "");
            if (string.IsNullOrEmpty(dir)) return null;
            EditorPrefs.SetString(LastDirKey, dir);
            return dir;
        }

        private static void Guard(Action action)
        {
            try
            {
                action();
            }
            catch (OperationCanceledException e)
            {
                Debug.LogWarning("[BowlingSim] " + e.Message);
            }
            catch (Exception e)
            {
                Debug.LogError("[BowlingSim] " + e);
            }
        }
    }
}
