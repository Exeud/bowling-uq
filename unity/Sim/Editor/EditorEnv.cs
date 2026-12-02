using System;
using System.Diagnostics;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;
using Debug = UnityEngine.Debug;

namespace ExeudVR.BowlingSim.EditorTools
{
    /// <summary>Editor-only environment helpers: globals from ProjectSettings, scene opening, git provenance.</summary>
    public static class EditorEnv
    {
        public const string SimFolder = "Assets/Experiences/Bowling/Scripts/Sim";

        public static string ProjectRoot => Path.GetDirectoryName(Application.dataPath);

        /// <summary>Runtime globals plus the values only ProjectSettings/DynamicsManager.asset exposes.</summary>
        public static PhysicsGlobals CaptureGlobals()
        {
            PhysicsGlobals g = PhysicsGlobals.CaptureRuntime();
            UnityEngine.Object[] assets = AssetDatabase.LoadAllAssetsAtPath("ProjectSettings/DynamicsManager.asset");
            if (assets == null || assets.Length == 0) return g;
            var so = new SerializedObject(assets[0]);
            SerializedProperty p;
            if ((p = so.FindProperty("m_EnableEnhancedDeterminism")) != null) g.EnhancedDeterminism = p.boolValue;
            if ((p = so.FindProperty("m_ImprovedPatchFriction")) != null) g.ImprovedPatchFriction = p.boolValue;
            if ((p = so.FindProperty("m_AutoSyncTransforms")) != null) g.AutoSyncTransforms = p.boolValue;
            if ((p = so.FindProperty("m_FrictionType")) != null)
                g.FrictionType = p.intValue switch { 0 => "Patch", 1 => "OneDirectional", 2 => "TwoDirectional", _ => "unknown " + p.intValue };
            if ((p = so.FindProperty("m_SolverType")) != null)
                g.SolverType = p.intValue switch { 0 => "ProjectedGaussSeidel", 1 => "TemporalGaussSeidel", _ => "unknown " + p.intValue };
            return g;
        }

        /// <summary>Makes <paramref name="scenePath"/> the single open scene. Returns false if the user cancelled.</summary>
        public static bool OpenScene(string scenePath)
        {
            Scene active = SceneManager.GetActiveScene();
            if (active.path == scenePath && SceneManager.sceneCount == 1) return true;
            if (!Application.isBatchMode && !EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return false;
            EditorSceneManager.OpenScene(scenePath, OpenSceneMode.Single);
            return true;
        }

        /// <summary>Runs git in the project root; returns trimmed stdout or null on failure.</summary>
        public static string Git(string args)
        {
            try
            {
                var psi = new ProcessStartInfo("git", args)
                {
                    WorkingDirectory = ProjectRoot,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    UseShellExecute = false,
                    CreateNoWindow = true,
                };
                using Process proc = Process.Start(psi);
                string output = proc.StandardOutput.ReadToEnd();
                proc.WaitForExit(10000);
                return proc.ExitCode == 0 ? output.Trim() : null;
            }
            catch (Exception e)
            {
                Debug.LogWarning("[BowlingSim] git " + args + " failed: " + e.Message);
                return null;
            }
        }

        public static void FillProvenance(Manifest m, string scenePath)
        {
            m.UnityVersion = Application.unityVersion;
            m.Host = Environment.MachineName;
            m.Exeu6Commit = Git("rev-parse HEAD");
            string status = Git("status --porcelain");
            m.Exeu6Dirty = status == null ? (bool?)null : status.Length > 0;
            string simStatus = Git("status --porcelain -- \"" + SimFolder + "\"");
            m.HarnessDirty = simStatus == null ? (bool?)null : simStatus.Length > 0;
            m.ScenePath = scenePath;
            string full = Path.Combine(ProjectRoot, scenePath);
            m.SceneSha256 = File.Exists(full) ? SimJson.Sha256File(full) : null;
        }

        /// <summary>Value of "-name value" on the command line, or null.</summary>
        public static string Arg(string name)
        {
            string[] args = Environment.GetCommandLineArgs();
            for (int i = 0; i < args.Length - 1; i++)
                if (args[i] == name) return args[i + 1];
            return null;
        }

        public static bool Flag(string name) => Array.IndexOf(Environment.GetCommandLineArgs(), name) >= 0;

        public static void WriteReport(string fileName, string text)
        {
            string path = Path.Combine(ProjectRoot, "Logs", fileName);
            Directory.CreateDirectory(Path.GetDirectoryName(path));
            File.WriteAllText(path, text.Replace("\r\n", "\n"));
            Debug.Log(text + "\n[BowlingSim] Report written to " + path);
        }
    }
}
