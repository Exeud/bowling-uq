using System.Collections.Generic;

namespace ExeudVR.BowlingSim
{
    /// <summary>
    /// Oil pattern v1: friction as a function of down-lane distance z from ReleaseLine.
    /// Oiled (μ_oil) up to <see cref="OilLength"/>, dry (μ_dry) beyond, with an optional linear
    /// taper of width <see cref="TaperLength"/> centred on the boundary. Static = dynamic in each
    /// zone. One restitution value for every lane contact. Pure and thread-safe: it is evaluated
    /// inside the contact-modification callback.
    /// </summary>
    public sealed class OilPattern
    {
        public float OilLength = 12.44f;
        public float MuOil = 0.04f;
        public float MuDry = 0.20f;
        public float TaperLength = 0f;
        public float Restitution = 0.12f;

        /// <summary>μ at lane distance z. <paramref name="muOilScale"/> is the per-run lane perturbation.</summary>
        public float Mu(float z, float muOilScale = 1f) => Mu(z, OilLength, MuOil * muOilScale, MuDry, TaperLength);

        public static float Mu(float z, float oilLength, float muOil, float muDry, float taperLength)
        {
            if (taperLength <= 0f) return z < oilLength ? muOil : muDry;
            float start = oilLength - 0.5f * taperLength;
            if (z <= start) return muOil;
            if (z >= start + taperLength) return muDry;
            float w = (z - start) / taperLength;
            return muOil + (muDry - muOil) * w;
        }

        public List<string> Validate()
        {
            var errors = new List<string>();
            if (!(OilLength >= 0f)) errors.Add("oil.oil_length must be >= 0");
            if (!(MuOil >= 0f) || !(MuDry >= 0f)) errors.Add("oil.mu_oil and oil.mu_dry must be >= 0");
            if (!(TaperLength >= 0f)) errors.Add("oil.taper_length must be >= 0");
            if (!(Restitution >= 0f && Restitution <= 1f)) errors.Add("oil.restitution must be in [0, 1]");
            return errors;
        }
    }
}
