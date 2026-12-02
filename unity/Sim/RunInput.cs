namespace ExeudVR.BowlingSim
{
    /// <summary>
    /// One row of <c>inputs.jsonl</c>. Every row is complete: the realised release plus the
    /// realised perturbations, so re-running a row must reproduce its output exactly.
    /// </summary>
    public sealed class RunInput
    {
        public long RunId;
        public int DesignId;
        public int RepeatIdx;
        /// <summary>The release actually simulated (nominal + noise).</summary>
        public Release Release;
        /// <summary>The design point before noise. Recorded only; Unity ignores it.</summary>
        public Release Nominal;
        /// <summary>Optional; null means no deck perturbation and default pin mass.</summary>
        public DeckPerturbation Deck;
        /// <summary>Optional; null means no lane perturbation.</summary>
        public LanePerturbation Lane;
    }

    /// <summary>Post-release ball state in the lane frame (SI). See <see cref="ReleaseKinematics"/>.</summary>
    public sealed class Release
    {
        /// <summary>Release speed, m/s.</summary>
        public float V;
        /// <summary>Lateral position from the lane centreline, m (+x = bowler's right).</summary>
        public float X0;
        /// <summary>Height of the ball's lowest point above the lane surface, m.</summary>
        public float H0;
        /// <summary>Launch yaw from down-lane, rad (+ towards +x).</summary>
        public float Theta;
        /// <summary>Spin about the down-lane (+z) axis, rad/s. Positive hooks towards −x.</summary>
        public float OmegaZ;
    }

    /// <summary>Per-pin perturbations, indexed by pin number − 1 (standard 1–10 numbering).</summary>
    public sealed class DeckPerturbation
    {
        /// <summary>Lateral spot offset per pin, m. Null = zeros.</summary>
        public float[] Dx;
        /// <summary>Down-lane spot offset per pin, m. Null = zeros.</summary>
        public float[] Dz;
        /// <summary>Pin mass per pin, kg. Null = <see cref="PinSettings.DefaultMass"/>.</summary>
        public float[] Mass;
    }

    public sealed class LanePerturbation
    {
        /// <summary>Multiplier on μ_oil for this run.</summary>
        public float MuOilScale = 1f;
    }
}
