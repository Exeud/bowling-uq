using System;
using System.Collections.Generic;
using System.Globalization;
using UnityEngine;

namespace ExeudVR.BowlingSim
{
    /// <summary>
    /// Sets every per-body physics value from <see cref="SimSettings"/> and records what was
    /// applied (plan §2.3). Prefab values are never relied on: the ball prefabs carry linear
    /// damping 0.15 and angular damping 0.2, which the WP1.1 spike did not override.
    /// </summary>
    public static class BodySetup
    {
        public static BodyRecord ApplyBall(Rigidbody rb, BallSettings s)
        {
            Apply(rb, s.Mass, s.LinearDamping, s.AngularDamping, s.MaxAngularVelocity, s.SolverIterations,
                  s.SolverVelocityIterations, s.SleepThreshold, s.ContactOffset, ParseCcd(s.CollisionDetection));
            return Record(rb, "ball");
        }

        public static BodyRecord ApplyPin(Rigidbody rb, PinSettings s, float mass)
        {
            Apply(rb, mass, s.LinearDamping, s.AngularDamping, s.MaxAngularVelocity, s.SolverIterations,
                  s.SolverVelocityIterations, s.SleepThreshold, s.ContactOffset, ParseCcd(s.CollisionDetection));
            return Record(rb, rb.name);
        }

        /// <summary>Changes only the mass (per-trial deck perturbation); inertia follows automatically.</summary>
        public static void SetMass(Rigidbody rb, float mass)
        {
            if (rb.mass != mass) rb.mass = mass;
        }

        private static void Apply(Rigidbody rb, float mass, float linearDamping, float angularDamping, float maxAngularVelocity,
                                  int solverIterations, int solverVelocityIterations, float sleepThreshold,
                                  float contactOffset, CollisionDetectionMode ccd)
        {
            rb.automaticCenterOfMass = true;
            rb.automaticInertiaTensor = true;
            rb.mass = mass;
            rb.linearDamping = linearDamping;
            rb.angularDamping = angularDamping;
            rb.maxAngularVelocity = maxAngularVelocity;
            rb.maxDepenetrationVelocity = Physics.defaultMaxDepenetrationVelocity;
            rb.solverIterations = solverIterations;
            rb.solverVelocityIterations = solverVelocityIterations;
            rb.sleepThreshold = sleepThreshold;
            rb.useGravity = true;
            rb.interpolation = RigidbodyInterpolation.None;
            rb.constraints = RigidbodyConstraints.None;
            rb.isKinematic = false;
            rb.collisionDetectionMode = ccd;
            foreach (Collider c in rb.GetComponentsInChildren<Collider>(true))
                c.contactOffset = contactOffset;
        }

        public static CollisionDetectionMode ParseCcd(string name) =>
            (CollisionDetectionMode)Enum.Parse(typeof(CollisionDetectionMode), name, false);

        public static BodyRecord Record(Rigidbody rb, string label)
        {
            var colliders = new List<ColliderRecord>();
            foreach (Collider c in rb.GetComponentsInChildren<Collider>(true))
            {
                PhysicsMaterial m = c.sharedMaterial;
                colliders.Add(new ColliderRecord
                {
                    Type = c.GetType().Name,
                    ContactOffset = c.contactOffset,
                    Material = m != null ? m.name : null,
                    DynamicFriction = m != null ? m.dynamicFriction : (float?)null,
                    StaticFriction = m != null ? m.staticFriction : (float?)null,
                    Bounciness = m != null ? m.bounciness : (float?)null,
                    FrictionCombine = m != null ? m.frictionCombine.ToString() : null,
                    BounceCombine = m != null ? m.bounceCombine.ToString() : null,
                });
            }
            Vector3 inertia = rb.inertiaTensor, com = rb.centerOfMass;
            return new BodyRecord
            {
                Label = label,
                Layer = rb.gameObject.layer,
                Mass = rb.mass,
                LinearDamping = rb.linearDamping,
                AngularDamping = rb.angularDamping,
                MaxAngularVelocity = rb.maxAngularVelocity,
                MaxDepenetrationVelocity = rb.maxDepenetrationVelocity,
                SolverIterations = rb.solverIterations,
                SolverVelocityIterations = rb.solverVelocityIterations,
                SleepThreshold = rb.sleepThreshold,
                CollisionDetection = rb.collisionDetectionMode.ToString(),
                Interpolation = rb.interpolation.ToString(),
                InertiaTensor = new[] { inertia.x, inertia.y, inertia.z },
                CenterOfMass = new[] { com.x, com.y, com.z },
                Colliders = colliders,
            };
        }

        /// <summary>Checks a collider's material against the spec; returns problems (empty = matches).</summary>
        public static List<string> CheckMaterial(Collider c, MaterialSpec spec, string label)
        {
            var errors = new List<string>();
            PhysicsMaterial m = c.sharedMaterial;
            if (m == null) { errors.Add(label + ": no physics material (expected " + spec.Name + ")"); return errors; }
            if (m.name != spec.Name) errors.Add(label + ": material '" + m.name + "' (expected " + spec.Name + ")");
            Check(errors, label + " dynamic friction", m.dynamicFriction, spec.DynamicFriction);
            Check(errors, label + " static friction", m.staticFriction, spec.StaticFriction);
            Check(errors, label + " bounciness", m.bounciness, spec.Bounciness);
            if (m.frictionCombine.ToString() != spec.FrictionCombine)
                errors.Add(label + ": friction combine " + m.frictionCombine + " (expected " + spec.FrictionCombine + ")");
            if (m.bounceCombine.ToString() != spec.BounceCombine)
                errors.Add(label + ": bounce combine " + m.bounceCombine + " (expected " + spec.BounceCombine + ")");
            return errors;
        }

        private static void Check(List<string> errors, string what, float actual, float expected)
        {
            if (Mathf.Abs(actual - expected) > 1e-5f)
                errors.Add(what + " " + actual.ToString(CultureInfo.InvariantCulture) + " (expected " +
                           expected.ToString(CultureInfo.InvariantCulture) + ")");
        }
    }

    public sealed class BodyRecord
    {
        public string Label;
        public int Layer;
        public float Mass, LinearDamping, AngularDamping, MaxAngularVelocity, MaxDepenetrationVelocity;
        public int SolverIterations, SolverVelocityIterations;
        public float SleepThreshold;
        public string CollisionDetection, Interpolation;
        public float[] InertiaTensor, CenterOfMass;
        public List<ColliderRecord> Colliders;
    }

    public sealed class ColliderRecord
    {
        public string Type;
        public float ContactOffset;
        public string Material;
        public float? DynamicFriction, StaticFriction, Bounciness;
        public string FrictionCombine, BounceCombine;
    }

    /// <summary>
    /// Actual project-wide physics values. The runtime API covers most of them; the rest
    /// (auto-sync transforms, enhanced determinism, patch friction, friction and solver type) are only readable from
    /// ProjectSettings in the Editor, so the Editor fills them in (null = not verified).
    /// </summary>
    public sealed class PhysicsGlobals
    {
        public float[] Gravity;
        public float BounceThreshold, DefaultContactOffset, SleepThreshold, DefaultMaxAngularSpeed;
        public int DefaultSolverIterations, DefaultSolverVelocityIterations;
        public bool QueriesHitTriggers;
        public bool? AutoSyncTransforms, EnhancedDeterminism, ImprovedPatchFriction;
        public string FrictionType, SolverType;

        public static PhysicsGlobals CaptureRuntime()
        {
            Vector3 g = Physics.gravity;
            return new PhysicsGlobals
            {
                Gravity = new[] { g.x, g.y, g.z },
                BounceThreshold = Physics.bounceThreshold,
                DefaultContactOffset = Physics.defaultContactOffset,
                SleepThreshold = Physics.sleepThreshold,
                DefaultMaxAngularSpeed = Physics.defaultMaxAngularSpeed,
                DefaultSolverIterations = Physics.defaultSolverIterations,
                DefaultSolverVelocityIterations = Physics.defaultSolverVelocityIterations,
                QueriesHitTriggers = Physics.queriesHitTriggers,
            };
        }

        /// <summary>Compares with the expected values; returns mismatches (unverified values are reported too).</summary>
        public List<string> Compare(ExpectedGlobals e)
        {
            var errors = new List<string>();
            for (int i = 0; i < 3; i++)
                if (Mathf.Abs(Gravity[i] - e.Gravity[i]) > 1e-5f) errors.Add("gravity differs");
            Near(errors, "bounce threshold", BounceThreshold, e.BounceThreshold);
            Near(errors, "default contact offset", DefaultContactOffset, e.DefaultContactOffset);
            Near(errors, "sleep threshold", SleepThreshold, e.SleepThreshold);
            Near(errors, "default max angular speed", DefaultMaxAngularSpeed, e.DefaultMaxAngularSpeed);
            if (DefaultSolverIterations != e.DefaultSolverIterations) errors.Add("default solver iterations " + DefaultSolverIterations);
            if (DefaultSolverVelocityIterations != e.DefaultSolverVelocityIterations) errors.Add("default solver velocity iterations " + DefaultSolverVelocityIterations);
            if (QueriesHitTriggers != e.QueriesHitTriggers) errors.Add("queries hit triggers " + QueriesHitTriggers);
            if (AutoSyncTransforms != e.AutoSyncTransforms) errors.Add("auto sync transforms " + Show(AutoSyncTransforms));
            if (EnhancedDeterminism != e.EnhancedDeterminism) errors.Add("enhanced determinism " + Show(EnhancedDeterminism));
            if (ImprovedPatchFriction != e.ImprovedPatchFriction) errors.Add("improved patch friction " + Show(ImprovedPatchFriction));
            if (FrictionType != e.FrictionType) errors.Add("friction type " + (FrictionType ?? "unverified"));
            if (SolverType != e.SolverType) errors.Add("solver type " + (SolverType ?? "unverified"));
            return errors;
        }

        private static string Show(bool? b) => b.HasValue ? b.Value.ToString() : "unverified";

        private static void Near(List<string> errors, string what, float a, float b)
        {
            if (Mathf.Abs(a - b) > 1e-6f) errors.Add(what + " " + a.ToString(CultureInfo.InvariantCulture));
        }
    }
}
