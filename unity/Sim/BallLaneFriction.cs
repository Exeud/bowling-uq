using UnityEngine;

namespace ExeudVR.BowlingSim
{
    /// <summary>
    /// Isotropic Coulomb friction for the ball–lane contact, applied by the harness after each
    /// physics step (settings: <c>ball.lane_friction = "coulomb"</c>).
    ///
    /// Why: PhysX clamps each of its two friction rows to μN independently, in a basis that does
    /// not follow spin-induced slip. A sliding ball with side spin then gets lateral friction ≈ μN
    /// regardless of the slip direction (total up to √2·μN), so the hook saturates on the oil and
    /// skid-then-hook cannot happen (WP1.6 friction-direction probe, assessment F11).
    ///
    /// How: <see cref="LaneSurface"/> sets μ = 0 on ball–lane contacts, so PhysX resolves only the
    /// normal impulse (and restitution). After the step the normal impulse is recovered from the
    /// ball's vertical velocity change, J_n = m (Δv·n + g·n Δt) (exact for one contact on a plane),
    /// and the friction impulse J_t = −min(μ(z) J_n, |u| / (1/m + r²/I)) û is applied at the
    /// contact point, where u is the post-step slip of the contact point. The cap is the impulse
    /// that brings the slip to exactly zero, so a rolling ball stays rolling (static = dynamic μ).
    /// </summary>
    public static class BallLaneFriction
    {
        public const string Coulomb = "coulomb";
        public const string PhysX = "physx";

        /// <summary>
        /// Applies one step of friction. <paramref name="velocityBefore"/> is the ball's world
        /// velocity before Physics.Simulate. Returns the friction impulse magnitude applied, N·s.
        /// </summary>
        public static float Apply(Rigidbody ball, float radius, LaneFrame frame, OilPattern pattern, float muOilScale,
                                  Vector3 velocityBefore, float dt)
        {
            Vector3 n = frame.Up;
            float m = ball.mass;
            float jn = m * (Vector3.Dot(ball.linearVelocity - velocityBefore, n) - Vector3.Dot(Physics.gravity, n) * dt);
            if (jn <= 0f) return 0f;

            Vector3 rel = -radius * n;
            Vector3 v = ball.linearVelocity, w = ball.angularVelocity;
            Vector3 u = v + Vector3.Cross(w, rel);
            u -= Vector3.Dot(u, n) * n;
            float slip = u.magnitude;
            if (slip < 1e-7f) return 0f;

            // Effective mass of the contact point in the tangent plane of a sphere with isotropic inertia.
            float inertia = ball.inertiaTensor.x;
            float invEff = 1f / m + radius * radius / inertia;
            float z = frame.ToLanePoint(ball.position + rel).z;
            float mu = pattern.Mu(z, muOilScale);
            float jt = Mathf.Min(mu * jn, slip / invEff);
            Vector3 impulse = -jt / slip * u;

            ball.linearVelocity = v + impulse / m;
            ball.angularVelocity = w + Vector3.Cross(rel, impulse) / inertia;
            return jt;
        }
    }
}
