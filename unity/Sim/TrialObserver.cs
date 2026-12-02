using UnityEngine;

namespace ExeudVR.BowlingSim
{
    /// <summary>
    /// Per-step observation of one trial (plan §2.6) and the removal rule (§2.5). Call
    /// <see cref="Begin"/> after the ball is released, <see cref="Step"/> after every
    /// Physics.Simulate, then <see cref="Fill"/>. All quantities are in the lane frame.
    /// </summary>
    public sealed class TrialObserver
    {
        public const float OnLaneTolerance = 0.002f;     // ball underside within 2 mm of the lane
        public const float PinMotionSpeed = 0.01f;       // a pin moving faster than this has been hit, m/s
        public const float ReboundSpeed = 0.1f;          // upward speed that counts as a rebound (hop >= 0.5 mm), m/s
        public const float LandingWindow = 0.5f;         // s after the first impact for vy_out / hop_max
        public const float BallStopSpeed = 0.01f;        // ball at rest on the lane, m/s

        private readonly LaneRig rig;
        private readonly LaneFrame frame;
        private readonly SimSettings settings;
        private readonly float r, g;
        private readonly float sideLimit, endLimit;

        private BodyState prev;
        private bool hasPrev;
        private float t;

        // Observations
        private bool landed, rising;
        private float landingT;
        private bool pinContacted, entryRecorded;
        private int lastMask = -1;
        private float quietSince;
        public RunOutput Result { get; private set; }

        public bool BallDone { get; private set; }
        public bool Settled { get; private set; }
        /// <summary>Latest lane-frame ball state (valid while the ball is on the lane).</summary>
        public BodyState Lane => prev;

        public TrialObserver(LaneRig rig)
        {
            this.rig = rig;
            frame = rig.Frame;
            settings = rig.Settings;
            r = rig.BallRadius;
            g = -Physics.gravity.y;
            sideLimit = frame.HalfWidth + (2f * settings.Removal.SideFraction - 1f) * r;
            endLimit = frame.LaneEndZ + settings.Removal.EndMarginRadii * r;
        }

        /// <summary>|x| at which the ball is removed at the side, m.</summary>
        public float SideLimit => sideLimit;

        public void Begin(long runId)
        {
            Result = new RunOutput { RunId = runId };
            prev = ReleaseKinematics.ToLane(new BodyState
            {
                Position = rig.Ball.position, LinearVelocity = rig.Ball.linearVelocity, AngularVelocity = rig.Ball.angularVelocity,
            }, frame);
            hasPrev = true;
            t = 0f;
            landed = rising = pinContacted = entryRecorded = false;
            lastMask = -1;
            quietSince = 0f;
            BallDone = Settled = false;
        }

        public void Step(float dt)
        {
            t += dt;
            RunOutput o = Result;
            o.Steps++;

            // Pins: first contact, removal of pins that fell off the deck, and quietness.
            bool quiet = true;
            SettleSettings q = settings.Settle;
            foreach (SimPin pin in rig.Pins)
            {
                if (pin.Parked) continue;
                Rigidbody b = pin.Body;
                if (frame.ToLanePoint(b.position).y < -settings.Pins.FallDepth)
                {
                    rig.ParkPin(pin);
                    continue;
                }
                if (!pinContacted && (b.linearVelocity.sqrMagnitude > PinMotionSpeed * PinMotionSpeed ||
                                      b.angularVelocity.sqrMagnitude > 1e-4f))
                    OnFirstPinContact();
                if (b.IsSleeping()) continue;
                bool standing = Vector3.Angle(pin.Axis, frame.Up) <= settings.Pins.TiltDownAngle * Mathf.Rad2Deg;
                if (standing ? (b.linearVelocity.sqrMagnitude > q.StandingSpeed * q.StandingSpeed ||
                                b.angularVelocity.sqrMagnitude > q.StandingAngularSpeed * q.StandingAngularSpeed)
                             : b.linearVelocity.sqrMagnitude > q.LyingSpeed * q.LyingSpeed)
                    quiet = false;
            }

            if (!BallDone) StepBall(dt);

            PinCount c = PinCounter.Count(rig);
            int mask = c.Mask | (c.MaskTilt << 10);
            if (!quiet || !BallDone || mask != lastMask) quietSince = t;
            lastMask = mask;
            bool done = BallDone && t - quietSince >= q.QuietTime - 0.5f * dt;

            if (!done && t >= settings.TMax - 0.5f * dt) o.Timeout = true;
            Settled = done || o.Timeout;
            if (Settled) o.TSettle = t;
        }

        private void StepBall(float dt)
        {
            RunOutput o = Result;
            Rigidbody ball = rig.Ball;
            BodyState s = ReleaseKinematics.ToLane(new BodyState
            {
                Position = ball.position, LinearVelocity = ball.linearVelocity, AngularVelocity = ball.angularVelocity,
            }, frame);
            Vector3 p = s.Position, v = s.LinearVelocity;
            float height = p.y - r;                  // underside above the lane surface
            Vector2 slip = ReleaseKinematics.PlanarSlip(v, s.AngularVelocity, r);

            // Landing: the first step whose vertical velocity rose against gravity.
            if (!landed && hasPrev && v.y - prev.LinearVelocity.y > -0.5f * g * dt)
            {
                landed = true;
                landingT = t;
                o.LandingZ = p.z;
                o.LandingVyIn = prev.LinearVelocity.y;
                o.LandingVyOut = v.y;
                o.HopMax = height;
                o.BreakpointZ = p.z;
                o.BreakpointX = p.x;
            }
            if (landed)
            {
                if (t - landingT <= LandingWindow)
                {
                    o.LandingVyOut = Mathf.Max(o.LandingVyOut ?? v.y, v.y);
                    o.HopMax = Mathf.Max(o.HopMax ?? height, height);
                }
                if (!rising && v.y > ReboundSpeed) { rising = true; o.Rebounds++; }
                else if (rising && v.y <= 0f) rising = false;
            }

            bool onLane = landed && height < OnLaneTolerance;
            if (onLane && o.SkidEndZ == null && slip.magnitude < settings.SlipEpsilon) o.SkidEndZ = p.z;
            if (hasPrev && prev.Position.z < frame.OilBoundaryZ && p.z >= frame.OilBoundaryZ && o.OilExitSlip == null)
                o.OilExitSlip = slip.magnitude;

            if (landed && !entryRecorded && !pinContacted && p.x > (o.BreakpointX ?? float.NegativeInfinity))
            {
                o.BreakpointX = p.x;
                o.BreakpointZ = p.z;
            }

            if (!entryRecorded && !pinContacted && hasPrev && prev.Position.z < frame.HeadPinZ && p.z >= frame.HeadPinZ)
            {
                float f = (frame.HeadPinZ - prev.Position.z) / (p.z - prev.Position.z);
                Vector3 pv = Vector3.Lerp(prev.LinearVelocity, v, f);
                o.EntryX = Mathf.Lerp(prev.Position.x, p.x, f);
                o.EntryAngle = Mathf.Atan2(pv.x, pv.z);
                entryRecorded = true;
            }

            // Removal rule (first that fires).
            string exit = null;
            if (Mathf.Abs(p.x) >= sideLimit) exit = "side";
            else if (p.z >= endLimit) exit = "end";
            else if (p.y < -settings.Removal.FellDepth) exit = "fell";
            if (exit != null)
            {
                o.ExitReason = exit;
                o.ExitZ = p.z;
                o.ExitX = p.x;
                o.Gutter = exit == "side" && !pinContacted;
                rig.ParkBall();
                BallDone = true;
            }
            else if (landed && ball.linearVelocity.magnitude < BallStopSpeed && ball.IsSleeping())
                BallDone = true;

            prev = s;
            hasPrev = true;
        }

        private void OnFirstPinContact()
        {
            pinContacted = true;
            RunOutput o = Result;
            if (BallDone || !hasPrev) return;
            o.FirstPinContactZ = prev.Position.z;
            if (!entryRecorded && prev.LinearVelocity.z > 1e-3f)
            {
                // The last pre-contact state, extrapolated linearly to the head-pin plane.
                Vector3 p = prev.Position, v = prev.LinearVelocity;
                o.EntryX = p.x + v.x / v.z * (frame.HeadPinZ - p.z);
                o.EntryAngle = Mathf.Atan2(v.x, v.z);
                o.EntryExtrapolated = true;
                entryRecorded = true;
            }
        }

        /// <summary>Adds the pin count and state hash to the result.</summary>
        public RunOutput Fill()
        {
            RunOutput o = Result;
            PinCount c = PinCounter.Count(rig);
            o.PinsDown = c.Down;
            o.PinMask = c.Mask;
            o.PinsDownTilt = c.DownTilt;
            o.CounterDisagree = c.Disagree;
            o.Strike = c.Down == 10;
            o.StateHash = rig.StateHash();
            foreach (SimPin pin in rig.Pins)
                if (!pin.Parked && !pin.Body.IsSleeping()) o.AwakeMask |= 1 << (pin.Number - 1);
            return o;
        }
    }
}
