using System.Collections.Generic;
using System.IO;
using System.Security.Cryptography;
using System.Text;
using Newtonsoft.Json;
using Newtonsoft.Json.Serialization;

namespace ExeudVR.BowlingSim
{
    /// <summary>
    /// JSON and JSON Lines I/O for the harness. snake_case names, strict on unknown fields (so
    /// schema drift between Python and C# fails loudly), invariant culture, UTF-8 without BOM,
    /// "\n" line endings.
    /// </summary>
    public static class SimJson
    {
        private static readonly UTF8Encoding Utf8 = new UTF8Encoding(false);

        public static readonly JsonSerializerSettings Settings = new JsonSerializerSettings
        {
            ContractResolver = new DefaultContractResolver { NamingStrategy = new SnakeCaseNamingStrategy() },
            MissingMemberHandling = MissingMemberHandling.Error,
            NullValueHandling = NullValueHandling.Include,
            FloatFormatHandling = FloatFormatHandling.String,
            Culture = System.Globalization.CultureInfo.InvariantCulture,
        };

        public static string Serialize(object value, bool indented) =>
            JsonConvert.SerializeObject(value, indented ? Formatting.Indented : Formatting.None, Settings);

        public static T Deserialize<T>(string json) => JsonConvert.DeserializeObject<T>(json, Settings);

        public static T ReadFile<T>(string path) => Deserialize<T>(File.ReadAllText(path, Utf8));

        public static void WriteFile(string path, object value) =>
            File.WriteAllText(path, Serialize(value, true).Replace("\r\n", "\n") + "\n", Utf8);

        public static List<T> ReadLines<T>(string path)
        {
            var rows = new List<T>();
            int lineNo = 0;
            foreach (string line in File.ReadLines(path, Utf8))
            {
                lineNo++;
                if (string.IsNullOrWhiteSpace(line)) continue;
                try
                {
                    rows.Add(Deserialize<T>(line));
                }
                catch (JsonException e)
                {
                    throw new InvalidDataException(path + ":" + lineNo + ": " + e.Message, e);
                }
            }
            return rows;
        }

        public static void WriteLines<T>(string path, IEnumerable<T> rows)
        {
            using var writer = new StreamWriter(path, false, Utf8) { NewLine = "\n" };
            foreach (T row in rows) writer.WriteLine(Serialize(row, false));
        }

        /// <summary>An output row as JSON with the wall time removed, for determinism comparisons.</summary>
        public static string Comparable(RunOutput output)
        {
            double wall = output.WallMs;
            output.WallMs = 0;
            string json = Serialize(output, false);
            output.WallMs = wall;
            return json;
        }

        public static string Sha256File(string path)
        {
            using var sha = SHA256.Create();
            using FileStream stream = File.OpenRead(path);
            return Hex(sha.ComputeHash(stream));
        }

        public static string Sha256Text(string text)
        {
            using var sha = SHA256.Create();
            return Hex(sha.ComputeHash(Utf8.GetBytes(text)));
        }

        private static string Hex(byte[] bytes)
        {
            var sb = new StringBuilder(bytes.Length * 2);
            foreach (byte b in bytes) sb.Append(b.ToString("x2"));
            return sb.ToString();
        }
    }
}
