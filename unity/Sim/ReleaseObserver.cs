using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using UnityEngine;

namespace ExeudVR.BowlingSim
{
    /// <summary>
    /// Logs real throws (WP1.8): when a ball crosses the release line going down-lane, its state
    /// is converted to the lane frame and appended as one JSON line. Used to size the design box
    /// (WP2.2) and reused by the in-scene emulator (WP7).
    ///
    /// Add to a lane root (menu: ExeudVR/BowlingSim/Throw logger) and enter Play. A throw is one
    /// row: the five release inputs plus diagnostics (vertical velocity, full spin, ball and lane
    /// names, UTC time). Rows are written only for balls crossing within the lane width, so a
    /// throw on a neighbouring lane is ignored.
    ///
    /// Desktop throws carry little spin, so ω_z will be near zero; the log sizes v, x₀, h₀, θ.
    /// Friction after the release does not matter here: the state is captured at the line.
    /// </summary>
    [AddComponentMenu("ExeudVR/BowlingSim/Release Observer")]
    public sealed class ReleaseObserver : MonoBehaviour
    {
        [Tooltip("Lane root holding Lane, ReleaseLine, PinSpawnPosition. Defaults to this transform.")]
        public Transform LaneRoot;
        [Tooltip("Output .jsonl, relative to the project root unless rooted.")]
        public string OutputPath = "Tools/BowlingSim/bowling-uq/data/human_throws.jsonl";
        [Tooltip("Minimum down-lane speed at the line for a crossing to count as a throw, m/s.")]
        public float MinSpeed = 2f;
        [Tooltip("Reject crossings with |x0| beyond half-width plus this margin, m.")]
        public float WidthMargin = 0.2f;

        [Serializable]
        public sealed class ThrowRow
        {
            public float V, X0, H0, Theta, OmegaZ;
            public float Vy, OmegaX, OmegaY, Speed3d;
            public string Ball, Lane, Utc;
        }

        private LaneFrame frame;
        private readonly List<Rigidbody> balls = new List<Rigidbody>();
        private readonly Dictionary<int, float> lastZ = new Dictionary<int, float>();
        private float nextScan;
        private int count;

        private void Start()
        {
            Transform root = LaneRoot != null ? LaneRoot : transform;
            var settings = new SimSettings();
            GameObject rack = Resources.Load<GameObject>(settings.Pins.Rack);
            if (rack == null) throw new InvalidOperationException("Resources prefab '" + settings.Pins.Rack + "' not found.");
            frame = LaneFrame.FromScene(root, rack.transform, settings.Oil.OilLength);
            Debug.Log("[ReleaseObserver] logging throws on '" + root.name + "' to " + ResolvedPath());
        }

        private string ResolvedPath()
        {
            string path = OutputPath;
            if (!Path.IsPathRooted(path))
                path = Path.Combine(Path.GetFullPath(Path.Combine(Application.dataPath, "..")), path);
            return path;
        }

        private void FixedUpdate()
        {
            if (frame == null) return;
            if (Time.time >= nextScan)
            {
                nextScan = Time.time + 0.5f;
                balls.Clear();
                foreach (Rigidbody rb in FindObjectsByType<Rigidbody>(FindObjectsSortMode.None))
                    if (rb.name.Contains("lb")) balls.Add(rb);
            }

            foreach (Rigidbody rb in balls)
            {
                if (rb == null) continue;
                Vector3 lane = frame.ToLanePoint(rb.position);
                int id = rb.GetInstanceID();
                bool had = lastZ.TryGetValue(id, out float prev);
                lastZ[id] = lane.z;
                if (!had || prev >= 0f || lane.z < 0f) continue;

                Vector3 v = frame.ToLaneVector(rb.linearVelocity);
                if (v.z < MinSpeed) continue;
                if (Mathf.Abs(lane.x) > frame.HalfWidth + WidthMargin) continue;

                float radius = BallRadius(rb);
                Vector3 w = frame.ToLaneVector(rb.angularVelocity);
                var row = new ThrowRow
                {
                    V = Mathf.Sqrt(v.x * v.x + v.z * v.z),
                    X0 = lane.x,
                    H0 = lane.y - radius,
                    Theta = Mathf.Atan2(v.x, v.z),
                    OmegaZ = w.z,
                    Vy = v.y,
                    OmegaX = w.x,
                    OmegaY = w.y,
                    Speed3d = v.magnitude,
                    Ball = rb.name,
                    Lane = (LaneRoot != null ? LaneRoot : transform).name,
                    Utc = DateTime.UtcNow.ToString("o", CultureInfo.InvariantCulture),
                };
                Append(row);
            }
        }

        private static float BallRadius(Rigidbody rb)
        {
            SphereCollider sphere = rb.GetComponentInChildren<SphereCollider>();
            if (sphere == null) return 0.108f;
            Vector3 s = sphere.transform.lossyScale;
            return sphere.radius * Mathf.Max(s.x, Mathf.Max(s.y, s.z));
        }

        private void Append(ThrowRow row)
        {
            string path = ResolvedPath();
            Directory.CreateDirectory(Path.GetDirectoryName(path));
            File.AppendAllText(path, SimJson.Serialize(row, false).Replace("\r\n", "\n") + "\n", new UTF8Encoding(false));
            count++;
            Debug.Log(string.Format(CultureInfo.InvariantCulture,
                "[ReleaseObserver] throw {0}: v={1:0.00} x0={2:+0.000;-0.000} h0={3:0.000} theta={4:+0.0;-0.0}° omega_z={5:0.0}",
                count, row.V, row.X0, row.H0, row.Theta * Mathf.Rad2Deg, row.OmegaZ));
        }
    }
}
