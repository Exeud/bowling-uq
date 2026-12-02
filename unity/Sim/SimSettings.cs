using System;
using System.Collections.Generic;

namespace ExeudVR.BowlingSim
{
    /// <summary>
    /// Harness settings, one per dataset (<c>sim_settings.json</c>). Every physics value the
    /// simulation depends on is either set from here (per body) or asserted against here
    /// (globals). SI units throughout. Serialised with snake_case names (<see cref="SimJson"/>).
    /// </summary>
    public sealed class SimSettings
    {
        public const string CurrentSchema = "bowling-uq.sim_settings.v1";

        public string Schema = CurrentSchema;
        public string Scene = "Assets/Experiences/Bowling/Scenes/BowlingSim.unity";
        public string LanePath = "BowlingLanes3up/Lane2";

        /// <summary>Physics step passed to Physics.Simulate, s.</summary>
        public float Dt = 0.01f;
        /// <summary>Sim-time cap per trial, s.</summary>
        public float TMax = 8f;
        /// <summary>Contact-point slip speed below which the ball counts as rolling, m/s.</summary>
        public float SlipEpsilon = 0.02f;
        /// <summary>Sim time the rack is left to settle (no ball) before home poses are stored, s.</summary>
        public float RackSettleTime = 2f;
        /// <summary>
        /// "fresh_scene": every trial in a new physics scene (history-independent, the default for data);
        /// "teleport": one world reused, pins moved back between trials (history-dependent; audit only).
        /// </summary>
        public string ResetMode = ResetModes.FreshScene;
        /// <summary>Name of the Python noise model that produced the inputs. Recorded only.</summary>
        public string NoiseModel = "none";

        public BallSettings Ball = new BallSettings();
        public PinSettings Pins = new PinSettings();
        public LaneSurfaceSettings LaneSurface = new LaneSurfaceSettings();
        public OilPattern Oil = new OilPattern();
        public RemovalSettings Removal = new RemovalSettings();
        public SettleSettings Settle = new SettleSettings();
        public ExpectedGlobals Globals = new ExpectedGlobals();

        /// <summary>Returns a list of problems; empty when the settings are usable.</summary>
        public List<string> Validate()
        {
            var errors = new List<string>();
            if (Schema != CurrentSchema) errors.Add("schema '" + Schema + "' is not '" + CurrentSchema + "'");
            if (!(Dt > 0f && Dt <= 0.05f)) errors.Add("dt must be in (0, 0.05] s");
            if (!(TMax > 0f)) errors.Add("t_max must be positive");
            if (!(SlipEpsilon > 0f)) errors.Add("slip_epsilon must be positive");
            if (!(RackSettleTime >= 0f)) errors.Add("rack_settle_time must be >= 0");
            if (ResetMode != ResetModes.FreshScene && ResetMode != ResetModes.Teleport)
                errors.Add("reset_mode must be '" + ResetModes.FreshScene + "' or '" + ResetModes.Teleport + "'");
            if (Ball == null || Pins == null || LaneSurface == null || Oil == null || Removal == null || Settle == null || Globals == null)
                errors.Add("all settings sections must be present");
            else
            {
                if (!(Ball.Mass > 0f)) errors.Add("ball.mass must be positive");
                if (Ball.LaneFriction != BallLaneFriction.Coulomb && Ball.LaneFriction != BallLaneFriction.PhysX)
                    errors.Add("ball.lane_friction must be '" + BallLaneFriction.Coulomb + "' or '" + BallLaneFriction.PhysX + "'");
                if (!(Pins.DefaultMass > 0f)) errors.Add("pins.default_mass must be positive");
                if (!(Removal.SideFraction > 0.5f && Removal.SideFraction <= 1f)) errors.Add("removal.side_fraction must be in (0.5, 1]");
                errors.AddRange(Oil.Validate());
            }
            return errors;
        }

        public SimSettings Clone() => SimJson.Deserialize<SimSettings>(SimJson.Serialize(this, false));
    }

    public static class ResetModes
    {
        public const string FreshScene = "fresh_scene";
        public const string Teleport = "teleport";
    }

    /// <summary>Expected values for a physics material. Asserted, not set (materials are shared assets).</summary>
    public sealed class MaterialSpec
    {
        public string Name;
        public float DynamicFriction;
        public float StaticFriction;
        public float Bounciness;
        public string FrictionCombine;
        public string BounceCombine;
    }

    public sealed class BallSettings
    {
        /// <summary>Resources prefab and child: "Balls/Ten lb" loads Resources/Balls and takes child "Ten lb".</summary>
        public string Prefab = "Balls/Ten lb";
        public float Mass = 4.536f;
        /// <summary>Expected collider radius (asserted against the prefab), m.</summary>
        public float Radius = 0.2159f / 2f;
        public float LinearDamping = 0f;
        public float AngularDamping = 0.005f;
        public float MaxAngularVelocity = 50f;
        public int SolverIterations = 24;
        public int SolverVelocityIterations = 12;
        public float SleepThreshold = 0.01f;
        public float ContactOffset = 0.01f;
        public string CollisionDetection = "ContinuousSpeculative";
        /// <summary>
        /// Ball–lane friction model: "coulomb" (harness-applied isotropic Coulomb, PhysX friction
        /// zeroed on those contacts; see <see cref="BallLaneFriction"/>) or "physx" (PhysX patch friction).
        /// </summary>
        public string LaneFriction = BallLaneFriction.Coulomb;
        public MaterialSpec Material = new MaterialSpec
        {
            Name = "BallPhysMat", DynamicFriction = 0.12f, StaticFriction = 0.2f, Bounciness = 0.65f,
            FrictionCombine = "Minimum", BounceCombine = "Multiply",
        };
    }

    public sealed class PinSettings
    {
        public string Prefab = "Pin";
        /// <summary>Resources prefab whose children Pin1..Pin10 give the rack layout relative to PinSpawnPosition.</summary>
        public string Rack = "PinPackEmpty";
        public float DefaultMass = 1.6f;
        public float LinearDamping = 0.2f;
        public float AngularDamping = 0.1f;
        public float MaxAngularVelocity = 40f;
        public int SolverIterations = 24;
        public int SolverVelocityIterations = 12;
        public float SleepThreshold = 0.01f;
        public float ContactOffset = 0.01f;
        public string CollisionDetection = "Continuous";
        /// <summary>A pin whose centre falls this far below the lane surface is parked (counts as down), m.</summary>
        public float FallDepth = 0.2f;
        /// <summary>Tilt from lane-up above which the cross-check counts a pin as down, rad.</summary>
        public float TiltDownAngle = 45f * (float)(Math.PI / 180.0);
        public MaterialSpec Material = new MaterialSpec
        {
            Name = "PinPhysMat", DynamicFriction = 0.15f, StaticFriction = 0.35f, Bounciness = 0.2f,
            FrictionCombine = "Average", BounceCombine = "Minimum",   // runtime value of the legacy-format asset (YAML says 1)
        };
    }

    public sealed class LaneSurfaceSettings
    {
        public float ContactOffset = 0.01f;
    }

    /// <summary>Ball removal rule (assessment R28). The ball is parked at the first rule that fires.</summary>
    public sealed class RemovalSettings
    {
        /// <summary>Side exit once this fraction of the ball's width is outside the lane: |x| ≥ w/2 + (2f − 1)·r.</summary>
        public float SideFraction = 0.8f;
        /// <summary>End exit once the centre is this many radii beyond the lane collider's end.</summary>
        public float EndMarginRadii = 1f;
        /// <summary>Fell once the centre is this far below the lane surface, m.</summary>
        public float FellDepth = 0.2f;
    }

    /// <summary>
    /// When a trial is over. Fallen pins can roll slowly on the deck for many seconds and keep
    /// neighbours awake, so "all pins asleep" is too strict. A trial settles once the ball is done
    /// and, for <see cref="QuietTime"/>, the pin mask (both criteria) has not changed, every standing
    /// pin is still, and every lying pin is slow.
    /// </summary>
    public sealed class SettleSettings
    {
        public float QuietTime = 1f;
        /// <summary>Standing pins: linear (m/s) and angular (rad/s) speed limits.</summary>
        public float StandingSpeed = 0.02f;
        public float StandingAngularSpeed = 0.2f;
        /// <summary>Lying pins: linear speed limit, m/s.</summary>
        public float LyingSpeed = 0.3f;
    }

    /// <summary>Project-wide physics values. The harness cannot set these per body, so it checks them.</summary>
    public sealed class ExpectedGlobals
    {
        public float[] Gravity = { 0f, -9.81f, 0f };
        public float BounceThreshold = 0.5f;
        public float DefaultContactOffset = 0.01f;
        public float SleepThreshold = 0.01f;
        public int DefaultSolverIterations = 24;
        public int DefaultSolverVelocityIterations = 12;
        public float DefaultMaxAngularSpeed = 40f;
        public bool QueriesHitTriggers = true;
        public bool AutoSyncTransforms = false;
        public bool EnhancedDeterminism = true;
        public bool ImprovedPatchFriction = true;
        public string FrictionType = "Patch";
        public string SolverType = "ProjectedGaussSeidel";
    }
}
