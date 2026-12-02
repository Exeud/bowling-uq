namespace ExeudVR.BowlingSim
{
    /// <summary>
    /// One row of <c>outputs.jsonl</c> (plan §2.6). Lane-frame SI values; null = not observed.
    /// <c>pin_mask</c> bit (n − 1) is set when pin n is down.
    /// </summary>
    public sealed class RunOutput
    {
        public long RunId;
        /// <summary>Null on success; otherwise why the trial could not run.</summary>
        public string Error;

        // Landing
        public float? LandingZ;
        /// <summary>Vertical velocity just before the first lane impact, m/s (negative).</summary>
        public float? LandingVyIn;
        /// <summary>Peak vertical velocity just after the first lane impact, m/s.</summary>
        public float? LandingVyOut;
        /// <summary>Highest point of the ball's underside above the lane after the first impact, m.</summary>
        public float? HopMax;
        /// <summary>Number of rebounds off the lane (vertical velocity turning clearly upward).</summary>
        public int Rebounds;

        // Trajectory
        public float? EntryX;
        public float? EntryAngle;
        public bool EntryExtrapolated;
        public float? FirstPinContactZ;
        public float? SkidEndZ;
        public float? BreakpointZ;
        public float? BreakpointX;
        public float? OilExitSlip;

        // Outcome
        public int PinsDown;
        public int PinMask;
        public bool Strike;
        public bool Gutter;
        /// <summary>"side", "end", "fell" or "none".</summary>
        public string ExitReason = "none";
        public float? ExitZ;
        public float? ExitX;
        public int PinsDownTilt;
        public bool CounterDisagree;

        // Run bookkeeping
        public float TSettle;
        public bool Timeout;
        /// <summary>Pins still awake (not sleeping) at the end; bit n − 1 = pin n. Diagnostic.</summary>
        public int AwakeMask;
        public int Steps;
        /// <summary>FNV-1a hash of the final ball and pin poses (bit-level determinism check).</summary>
        public string StateHash;
        /// <summary>Wall time for the trial, ms. Excluded from determinism comparisons.</summary>
        public double WallMs;
    }
}
