using UnityEngine;

namespace ExeudVR.BowlingSim
{
    /// <summary>Rigid-body state: position, linear velocity, angular velocity.</summary>
    public struct BodyState
    {
        public Vector3 Position;
        public Vector3 LinearVelocity;
        public Vector3 AngularVelocity;
    }

    /// <summary>
    /// Release parameters → ball state (plan §2.6). Pure maths.
    ///
    /// In the lane frame: position (x₀, r + h₀, 0); velocity v·(sin θ, 0, cos θ); angular
    /// velocity (0, 0, ω_z). The slip of the contact point is u = v + ω × (−r ŷ); for ω = ω_z ẑ
    /// this gives u_x = +ω_z r, so friction acts along −x and positive ω_z hooks to the left
    /// (right-handed bowler). Unity's cross product is the usual component formula, and PhysX
    /// uses v_point = v + ω × r with it, so these signs hold in Unity's left-handed axes.
    /// </summary>
    public static class ReleaseKinematics
    {
        public static BodyState ToLane(Release release, float radius)
        {
            float s = Mathf.Sin(release.Theta), c = Mathf.Cos(release.Theta);
            return new BodyState
            {
                Position = new Vector3(release.X0, radius + release.H0, 0f),
                LinearVelocity = new Vector3(release.V * s, 0f, release.V * c),
                AngularVelocity = new Vector3(0f, 0f, release.OmegaZ),
            };
        }

        public static BodyState ToWorld(Release release, LaneFrame frame, float radius) =>
            ToWorld(ToLane(release, radius), frame);

        public static BodyState ToWorld(BodyState lane, LaneFrame frame) => new BodyState
        {
            Position = frame.ToWorldPoint(lane.Position),
            LinearVelocity = frame.ToWorldVector(lane.LinearVelocity),
            AngularVelocity = frame.ToWorldVector(lane.AngularVelocity),
        };

        public static BodyState ToLane(BodyState world, LaneFrame frame) => new BodyState
        {
            Position = frame.ToLanePoint(world.Position),
            LinearVelocity = frame.ToLaneVector(world.LinearVelocity),
            AngularVelocity = frame.ToLaneVector(world.AngularVelocity),
        };

        /// <summary>Velocity of the ball's lowest point: u = v + ω × (−r·up).</summary>
        public static Vector3 ContactSlip(Vector3 linearVelocity, Vector3 angularVelocity, float radius, Vector3 up) =>
            linearVelocity + Vector3.Cross(angularVelocity, -radius * up);

        /// <summary>Slip in the lane plane (lane-frame vectors, y component dropped).</summary>
        public static Vector2 PlanarSlip(Vector3 laneVelocity, Vector3 laneAngularVelocity, float radius)
        {
            Vector3 u = ContactSlip(laneVelocity, laneAngularVelocity, radius, Vector3.up);
            return new Vector2(u.x, u.z);
        }

        /// <summary>Angular velocity for pure rolling at lane velocity v (lane frame): ω = (v_z, 0, −v_x)/r.</summary>
        public static Vector3 RollingAngularVelocity(Vector3 laneVelocity, float radius) =>
            new Vector3(laneVelocity.z, 0f, -laneVelocity.x) / radius;
    }
}
