using System.Collections.Generic;
using System.Globalization;
using System.Text;
using UnityEditor;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace ExeudVR.BowlingSim.EditorTools
{
    /// <summary>
    /// A watched throw on the harness code path: the same <see cref="SimRunner"/>, settings, lane
    /// surface, ball–lane friction, observer and removal rule as a dataset run, but in the open
    /// scene (<see cref="DefaultSpace"/>) so it shows in the Scene view, and paced to wall-clock
    /// time. Not bit-comparable with dataset rows (the open scene is long-lived); see
    /// <see cref="ISimSpace"/>.
    ///
    /// Other rigidbodies in the scene are frozen while it runs; the spawned world is
    /// HideFlags.DontSave and removed afterwards. Do not save the scene while a throw is active.
    /// </summary>
    public static class VisualThrow
    {
        // ── Throw parameters (lane frame, SI) ───────────────────────────────
        private static readonly Release Throw = new Release { V = 8f, X0 = 0.15f, H0 = 0.15f, Theta = 0f, OmegaZ = 10f };
        private const float HoldSeconds = 5f;    // wall-clock hold before auto-cleanup

        private static SimRunner runner;
        private static double lastTick;
        private static float accumulator, endWallClock = -1f;
        private static float nextZSample;
        private static readonly List<Vector3> zSamples = new List<Vector3>();   // (z, x, speed)

        [MenuItem("ExeudVR/BowlingSim/Visual throw (watch in Scene view)", false, 41)]
        public static void Start()
        {
            if (EditorApplication.isPlayingOrWillChangePlaymode) { Debug.LogError("[BowlingSim] Exit play mode first."); return; }
            if (runner != null) { Debug.LogWarning("[BowlingSim] A visual throw is already running."); return; }
            var settings = new SimSettings();
            if (SceneManager.GetActiveScene().path != settings.Scene) { Debug.LogError("[BowlingSim] Open the BowlingSim scene first."); return; }

            try
            {
                runner = BowlingSimBatch.CreateRunner(settings, false, new DefaultSpace());
                runner.Begin(new RunInput { RunId = 0, Release = Throw });
            }
            catch (System.Exception e)
            {
                Debug.LogError("[BowlingSim] Visual throw failed to start: " + e);
                Cleanup();
                return;
            }
            accumulator = 0f;
            endWallClock = -1f;
            zSamples.Clear();
            nextZSample = 1f;
            lastTick = EditorApplication.timeSinceStartup;
            EditorApplication.update += Tick;
            Debug.Log("[BowlingSim] Visual throw started on " + settings.LanePath + " — watch the Scene view. " +
                      "(Do not save the scene; cleanup is automatic, or use 'Stop visual throw'.)");
        }

        [MenuItem("ExeudVR/BowlingSim/Stop visual throw + cleanup", false, 42)]
        public static void StopAndCleanup()
        {
            Cleanup();
            Debug.Log("[BowlingSim] Visual throw cleaned up. (After a script reload mid-throw, reopen the scene to restore frozen bodies.)");
        }

        private static void Tick()
        {
            if (runner == null) { EditorApplication.update -= Tick; return; }
            double now = EditorApplication.timeSinceStartup;
            float wall = (float)(now - lastTick);
            lastTick = now;
            float dt = runner.Settings.Dt;

            if (endWallClock < 0f)
            {
                accumulator += wall;
                int steps = 0;
                bool done = false;
                while (accumulator >= dt && steps < 20 && !done)
                {
                    done = runner.Step();
                    accumulator -= dt;
                    steps++;
                    if (!runner.Rig.BallParked)
                    {
                        BodyState s = runner.Observer.Lane;
                        while (s.Position.z >= nextZSample && zSamples.Count < 40)
                        {
                            zSamples.Add(new Vector3(nextZSample, s.Position.x, s.LinearVelocity.magnitude));
                            nextZSample += 1f;
                        }
                    }
                }
                if (accumulator > dt * 20) accumulator = 0f;   // editor stalled; don't spiral
                if (steps > 0) SceneView.RepaintAll();
                if (done)
                {
                    endWallClock = (float)now;
                    Report(runner.Finish());
                }
            }
            else if (now >= endWallClock + HoldSeconds)
            {
                Cleanup();
                Debug.Log("[BowlingSim] Visual throw finished and cleaned up.");
            }
        }

        private static void Report(RunOutput o)
        {
            var sb = new StringBuilder();
            sb.AppendLine("[BowlingSim] Visual throw: v " + F(Throw.V) + " m/s, x0 " + F(Throw.X0) + " m, h0 " + F(Throw.H0) +
                          " m, theta " + F(Throw.Theta) + " rad, omega_z " + F(Throw.OmegaZ) + " rad/s (+ hooks to -x)");
            sb.AppendLine("  outcome: " + SimJson.Serialize(o, false));
            sb.AppendLine("  trajectory (z along lane, x lateral, speed); oil ends at z = " + F(runner.Settings.Oil.OilLength) + ":");
            foreach (Vector3 s in zSamples)
                sb.AppendLine("    z " + s.x.ToString("0.#", CultureInfo.InvariantCulture) + "   x " + F(s.y) + "   v " + F(s.z) +
                              (Mathf.Abs(s.x - runner.Settings.Oil.OilLength) < 0.5f ? "   <-- oil line" : ""));
            EditorEnv.WriteReport("BowlingSimVisualThrow.txt", sb.ToString());
        }

        private static void Cleanup()
        {
            EditorApplication.update -= Tick;
            runner?.Dispose();
            runner = null;
            LaneRig.DestroyOrphans();
        }

        private static string F(float v) => v.ToString("0.###", CultureInfo.InvariantCulture);
    }
}
