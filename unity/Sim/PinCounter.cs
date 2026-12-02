using UnityEngine;

namespace ExeudVR.BowlingSim
{
    /// <summary>Pin count by two criteria. Masks: bit (n − 1) set when pin n is down.</summary>
    public struct PinCount
    {
        public int Down, Mask;
        public int DownTilt, MaskTilt;
        public bool Disagree => Mask != MaskTilt;
    }

    /// <summary>
    /// Non-destructive re-implementation of the game's criterion (KeepScore.CheckForFallenPins):
    /// a pin is standing while its first CapsuleCollider's bounds intersect the PinSetter's
    /// bounds. Cross-checked by tilt: down when the pin axis is more than the tilt threshold
    /// from lane-up. Parked (removed) pins are down under both.
    /// </summary>
    public static class PinCounter
    {
        public static PinCount Count(LaneRig rig)
        {
            var c = new PinCount();
            Bounds setter = rig.Source.PinSetterBounds;
            float tiltLimit = rig.Settings.Pins.TiltDownAngle * Mathf.Rad2Deg;
            foreach (SimPin pin in rig.Pins)
            {
                int bit = 1 << (pin.Number - 1);
                bool downBounds = pin.Parked || !pin.CountCollider.bounds.Intersects(setter);
                bool downTilt = pin.Parked || Vector3.Angle(pin.Axis, rig.Frame.Up) > tiltLimit;
                if (downBounds) { c.Down++; c.Mask |= bit; }
                if (downTilt) { c.DownTilt++; c.MaskTilt |= bit; }
            }
            return c;
        }
    }
}
