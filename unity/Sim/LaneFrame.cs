using System;
using UnityEngine;

namespace ExeudVR.BowlingSim
{
    /// <summary>
    /// Lane-local coordinates ↔ world. +z down-lane, +y up (lane-surface normal), +x to the
    /// bowler's right. The origin is on the lane surface (top of the <c>Lane</c> collider), on the
    /// collider's centreline, at the down-lane position of <c>ReleaseLine</c>. ReleaseLine's own
    /// lateral and vertical offsets from that origin are kept as diagnostics.
    /// Immutable and captured as matrices, so it is safe to use off the main thread.
    /// </summary>
    public sealed class LaneFrame
    {
        public readonly Matrix4x4 LaneToWorld;
        public readonly Matrix4x4 WorldToLane;
        public readonly Vector3 Origin, Right, Up, Forward;

        /// <summary>Half the lane collider's width, m.</summary>
        public readonly float HalfWidth;
        /// <summary>Lane z of the near and far ends of the lane collider, m.</summary>
        public readonly float LaneStartZ, LaneEndZ;
        /// <summary>Lane z and x of the head-pin spot (rack layout, before settling), m.</summary>
        public readonly float HeadPinZ, HeadPinX;
        /// <summary>Oil boundary (from the oil pattern), m.</summary>
        public readonly float OilBoundaryZ;
        /// <summary>ReleaseLine position relative to the origin: lateral (x) and vertical (y), m.</summary>
        public readonly float ReleaseLineOffsetX, ReleaseLineOffsetY;

        public LaneFrame(Vector3 origin, Vector3 right, Vector3 up, Vector3 forward, float halfWidth,
                         float laneStartZ, float laneEndZ, float headPinZ, float headPinX, float oilBoundaryZ,
                         float releaseLineOffsetX = 0f, float releaseLineOffsetY = 0f)
        {
            Origin = origin;
            Right = right.normalized;
            Up = up.normalized;
            Forward = forward.normalized;
            if (Mathf.Abs(Vector3.Dot(Right, Up)) > 1e-4f || Mathf.Abs(Vector3.Dot(Right, Forward)) > 1e-4f ||
                Mathf.Abs(Vector3.Dot(Up, Forward)) > 1e-4f)
                throw new ArgumentException("Lane frame axes must be orthogonal.");
            if (Vector3.Dot(Vector3.Cross(Up, Forward), Right) < 0.999f)
                throw new ArgumentException("Lane frame must satisfy right = up × forward (Unity convention).");

            var m = new Matrix4x4();
            m.SetColumn(0, new Vector4(Right.x, Right.y, Right.z, 0f));
            m.SetColumn(1, new Vector4(Up.x, Up.y, Up.z, 0f));
            m.SetColumn(2, new Vector4(Forward.x, Forward.y, Forward.z, 0f));
            m.SetColumn(3, new Vector4(origin.x, origin.y, origin.z, 1f));
            LaneToWorld = m;
            WorldToLane = m.inverse;

            HalfWidth = halfWidth;
            LaneStartZ = laneStartZ;
            LaneEndZ = laneEndZ;
            HeadPinZ = headPinZ;
            HeadPinX = headPinX;
            OilBoundaryZ = oilBoundaryZ;
            ReleaseLineOffsetX = releaseLineOffsetX;
            ReleaseLineOffsetY = releaseLineOffsetY;
        }

        public Vector3 ToLanePoint(Vector3 world) => WorldToLane.MultiplyPoint3x4(world);
        public Vector3 ToWorldPoint(Vector3 lane) => LaneToWorld.MultiplyPoint3x4(lane);
        public Vector3 ToLaneVector(Vector3 world) => WorldToLane.MultiplyVector(world);
        public Vector3 ToWorldVector(Vector3 lane) => LaneToWorld.MultiplyVector(lane);

        /// <summary>World rotation whose local axes are the lane axes.</summary>
        public Quaternion Rotation => Quaternion.LookRotation(Forward, Up);

        /// <summary>
        /// Measures the frame from a lane in the scene: <c>Lane</c> (BoxCollider), <c>ReleaseLine</c>
        /// and <c>PinSpawnPosition</c> under <paramref name="laneRoot"/>. The head pin comes from the
        /// rack template's <c>Pin1</c> child placed at PinSpawnPosition with identity rotation, as
        /// the game's ResetPins does.
        /// </summary>
        public static LaneFrame FromScene(Transform laneRoot, Transform rackTemplate, float oilBoundaryZ)
        {
            BoxCollider box = LaneParts.LaneCollider(laneRoot);
            Transform releaseLine = LaneParts.Required(laneRoot, "ReleaseLine");
            Transform pinSpawn = LaneParts.Required(laneRoot, "PinSpawnPosition");
            Transform pin1 = rackTemplate.Find("Pin1");
            if (pin1 == null) throw new InvalidOperationException("Rack template has no 'Pin1' child.");

            // Box axes in world space, scaled to the full box extent along each axis.
            Transform t = box.transform;
            Vector3 centre = t.TransformPoint(box.center);
            var axes = new Vector3[3];
            for (int i = 0; i < 3; i++)
            {
                Vector3 local = Vector3.zero;
                local[i] = box.size[i];
                axes[i] = t.TransformVector(local);
            }
            Array.Sort(axes, (a, b) => a.sqrMagnitude.CompareTo(b.sqrMagnitude));   // thickness, width, length

            Vector3 up = axes[0].normalized;
            if (Vector3.Dot(up, Vector3.up) < 0f) up = -up;
            Vector3 forward = axes[2].normalized;
            if (Vector3.Dot(pinSpawn.position - releaseLine.position, forward) < 0f) forward = -forward;
            Vector3 right = Vector3.Cross(up, forward).normalized;
            forward = Vector3.Cross(right, up).normalized;

            float halfThickness = 0.5f * axes[0].magnitude;
            float halfWidth = 0.5f * axes[1].magnitude;
            float halfLength = 0.5f * axes[2].magnitude;

            Vector3 topCentre = centre + up * halfThickness;
            Vector3 origin = topCentre + forward * Vector3.Dot(releaseLine.position - topCentre, forward);

            Vector3 rel = releaseLine.position - origin;
            Vector3 headPinWorld = pinSpawn.position + pin1.localPosition;
            Vector3 head = headPinWorld - origin;
            float centreZ = Vector3.Dot(centre - origin, forward);

            return new LaneFrame(origin, right, up, forward, halfWidth,
                centreZ - halfLength, centreZ + halfLength,
                Vector3.Dot(head, forward), Vector3.Dot(head, right), oilBoundaryZ,
                Vector3.Dot(rel, right), Vector3.Dot(rel, up));
        }

        public LaneFrameRecord ToRecord() => new LaneFrameRecord
        {
            Origin = V(Origin), Right = V(Right), Up = V(Up), Forward = V(Forward),
            HalfWidth = HalfWidth, LaneStartZ = LaneStartZ, LaneEndZ = LaneEndZ,
            HeadPinZ = HeadPinZ, HeadPinX = HeadPinX, OilBoundaryZ = OilBoundaryZ,
            ReleaseLineOffsetX = ReleaseLineOffsetX, ReleaseLineOffsetY = ReleaseLineOffsetY,
        };

        private static float[] V(Vector3 v) => new[] { v.x, v.y, v.z };
    }

    /// <summary>Serialisable copy of a <see cref="LaneFrame"/> for the manifest.</summary>
    public sealed class LaneFrameRecord
    {
        public float[] Origin, Right, Up, Forward;
        public float HalfWidth, LaneStartZ, LaneEndZ, HeadPinZ, HeadPinX, OilBoundaryZ;
        public float ReleaseLineOffsetX, ReleaseLineOffsetY;
    }

    /// <summary>Lookup of the named objects a lane must contain.</summary>
    public static class LaneParts
    {
        public static Transform Required(Transform laneRoot, string path)
        {
            Transform t = laneRoot.Find(path);
            if (t == null) throw new InvalidOperationException("'" + laneRoot.name + "' has no '" + path + "'.");
            return t;
        }

        public static BoxCollider LaneCollider(Transform laneRoot)
        {
            BoxCollider box = Required(laneRoot, "Lane").GetComponent<BoxCollider>();
            if (box == null) throw new InvalidOperationException("'" + laneRoot.name + "/Lane' has no BoxCollider.");
            return box;
        }

        public static Collider PinSetter(Transform laneRoot)
        {
            Collider c = Required(laneRoot, "LaneCheckColliders/PinSetter").GetComponent<Collider>();
            if (c == null) throw new InvalidOperationException("'" + laneRoot.name + "/LaneCheckColliders/PinSetter' has no collider.");
            return c;
        }
    }
}
