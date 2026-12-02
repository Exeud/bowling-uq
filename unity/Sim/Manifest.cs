using System.Collections.Generic;

namespace ExeudVR.BowlingSim
{
    /// <summary>Provenance for one dataset run (<c>manifest.json</c>, plan §3.3).</summary>
    public sealed class Manifest
    {
        public const string CurrentSchema = "bowling-uq.manifest.v1";

        public string Schema = CurrentSchema;
        public string DatasetId;
        public string CreatedUtc;
        public string FinishedUtc;
        public string Host;
        public string Invocation;          // "menu" or "batch"
        public string UnityVersion;
        public string Exeu6Commit;
        public bool? Exeu6Dirty;
        /// <summary>Uncommitted changes under the Sim folder (the harness itself).</summary>
        public bool? HarnessDirty;
        public string ScenePath;
        public string SceneSha256;
        public string SettingsSha256;
        public string InputsSha256;
        public string OutputsSha256;
        public string OutputsFile;

        public string ResetMode;
        public List<string> Statics;
        public LaneFrameRecord LaneFrame;
        public RackSettleRecord RackSettle;
        public BodyRecord Ball;
        public BodyRecord Pin;
        public PhysicsGlobals Globals;
        public List<string> GlobalProblems;
        public List<string> MaterialProblems;

        public ManifestCounts Counts = new ManifestCounts();
        public double TotalWallS;
        public double MeanWallMs;
    }

    public sealed class ManifestCounts
    {
        public int Inputs, Outputs, Errors, Timeouts, CounterDisagree, Gutters, Strikes, EntryExtrapolated;
    }
}
