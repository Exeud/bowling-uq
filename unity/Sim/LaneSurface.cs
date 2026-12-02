using System;
using System.Collections.Generic;
using System.Threading;
using Unity.Collections;
using UnityEngine;

namespace ExeudVR.BowlingSim
{
    /// <summary>
    /// Applies the oil pattern to one seamless lane collider by contact modification (plan §2.4).
    /// For every contact point on the lane: μ_static = μ_dynamic = μ(z) and bounciness = e, where
    /// z is the contact point's lane-frame distance. These are the combined values PhysX uses, so
    /// the other body's material does not enter lane contacts.
    ///
    /// The callback may run off the main thread: it reads only the immutable registry snapshot
    /// (instance ids, matrices, pattern values) and touches no Unity API except the pair methods.
    /// Not a MonoBehaviour: the harness runs in edit mode where no lifecycle runs. Register() /
    /// Dispose() bracket its use; a play-mode wrapper can do the same from OnEnable/OnDisable.
    /// </summary>
    public sealed class LaneSurface : IDisposable
    {
        private sealed class Entry
        {
            public int ColliderId;
            public Matrix4x4 WorldToLane;
            public float OilLength, MuOil, MuDry, Taper, Restitution;
            public LaneSurface Owner;
        }

        private static readonly object Gate = new object();
        private static Entry[] registry = new Entry[0];   // replaced, never mutated: lock-free reads
        private static bool subscribed;

        private readonly Collider collider;
        private readonly bool previousFlag;
        private readonly OilPattern pattern;
        private readonly LaneFrame frame;
        private float muOilScale = 1f;
        private bool registered;

        // Diagnostics (Interlocked; the callback may be concurrent).
        private long contactPoints, laneBallPoints;
        private int watchedColliderId;
        private volatile bool zeroWatchedFriction;
        private int watchedTouchedFlag;

        // Optional capture of (z, μ set, μ read back, e read back) for tests.
        private readonly List<Vector4> capture = new List<Vector4>();
        private int captureLimit;

        public LaneSurface(Collider laneCollider, LaneFrame frame, OilPattern pattern)
        {
            collider = laneCollider ?? throw new ArgumentNullException(nameof(laneCollider));
            this.frame = frame;
            this.pattern = pattern;
            previousFlag = laneCollider.hasModifiableContacts;
        }

        public OilPattern Pattern => pattern;
        public bool Registered => registered;

        /// <summary>Lane perturbation for the next trial(s): multiplier on μ_oil.</summary>
        public float MuOilScale
        {
            get => muOilScale;
            set
            {
                if (value == muOilScale) return;
                muOilScale = value;
                if (registered) Rebuild();
            }
        }

        /// <summary>Lane contact points modified since the last <see cref="ResetCounters"/>.</summary>
        public long ContactPoints => Interlocked.Read(ref contactPoints);
        /// <summary>Points of contacts between the lane and the watched collider.</summary>
        public long WatchedPoints => Interlocked.Read(ref laneBallPoints);

        /// <summary>Collider whose lane contacts are counted separately (usually the ball).</summary>
        public void Watch(Collider c) => watchedColliderId = c != null ? c.GetInstanceID() : 0;

        /// <summary>
        /// When true, contacts between the lane and the watched collider get μ = 0 (friction is then
        /// applied by <see cref="BallLaneFriction"/>); restitution is still set.
        /// </summary>
        public bool ZeroWatchedFriction
        {
            get => zeroWatchedFriction;
            set => zeroWatchedFriction = value;
        }

        /// <summary>True if the watched collider touched the lane since the last call (and clears it).</summary>
        public bool ConsumeWatchedTouched() => Interlocked.Exchange(ref watchedTouchedFlag, 0) != 0;

        public void ResetCounters()
        {
            Interlocked.Exchange(ref contactPoints, 0);
            Interlocked.Exchange(ref laneBallPoints, 0);
            Interlocked.Exchange(ref watchedTouchedFlag, 0);
        }

        /// <summary>Start recording up to <paramref name="limit"/> modified contact points.</summary>
        public void StartCapture(int limit)
        {
            lock (capture) { capture.Clear(); captureLimit = limit; }
        }

        /// <summary>Captured points as (lane z, μ set, dynamic μ read back, bounciness read back).</summary>
        public List<Vector4> StopCapture()
        {
            lock (capture)
            {
                captureLimit = 0;
                return new List<Vector4>(capture);
            }
        }

        public void Register()
        {
            if (registered) return;
            collider.hasModifiableContacts = true;
            registered = true;
            Rebuild();
        }

        public void Dispose()
        {
            if (!registered) return;
            registered = false;
            lock (Gate)
            {
                var list = new List<Entry>(registry);
                list.RemoveAll(e => e.Owner == this);
                registry = list.ToArray();
                if (registry.Length == 0 && subscribed)
                {
                    Physics.ContactModifyEvent -= OnModify;
                    Physics.ContactModifyEventCCD -= OnModify;
                    subscribed = false;
                }
            }
            if (collider != null) collider.hasModifiableContacts = previousFlag;
        }

        private void Rebuild()
        {
            var entry = new Entry
            {
                ColliderId = collider.GetInstanceID(),
                WorldToLane = frame.WorldToLane,
                OilLength = pattern.OilLength,
                MuOil = pattern.MuOil * muOilScale,
                MuDry = pattern.MuDry,
                Taper = pattern.TaperLength,
                Restitution = pattern.Restitution,
                Owner = this,
            };
            lock (Gate)
            {
                var list = new List<Entry>(registry);
                list.RemoveAll(e => e.Owner == this || e.ColliderId == entry.ColliderId);
                list.Add(entry);
                registry = list.ToArray();
                if (!subscribed)
                {
                    Physics.ContactModifyEvent += OnModify;
                    Physics.ContactModifyEventCCD += OnModify;
                    subscribed = true;
                }
            }
        }

        private static void OnModify(PhysicsScene scene, NativeArray<ModifiableContactPair> pairs)
        {
            Entry[] entries = registry;
            if (entries.Length == 0) return;

            for (int p = 0; p < pairs.Length; p++)
            {
                ModifiableContactPair pair = pairs[p];
                Entry e = null;
                int other = 0;
                for (int k = 0; k < entries.Length; k++)
                {
                    if (pair.colliderInstanceID == entries[k].ColliderId) { e = entries[k]; other = pair.otherColliderInstanceID; break; }
                    if (pair.otherColliderInstanceID == entries[k].ColliderId) { e = entries[k]; other = pair.colliderInstanceID; break; }
                }
                if (e == null) continue;

                LaneSurface owner = e.Owner;
                bool watched = other != 0 && other == owner.watchedColliderId;
                bool zero = watched && owner.zeroWatchedFriction;
                int n = pair.contactCount;
                for (int i = 0; i < n; i++)
                {
                    float z = e.WorldToLane.MultiplyPoint3x4(pair.GetPoint(i)).z;
                    float mu = zero ? 0f : OilPattern.Mu(z, e.OilLength, e.MuOil, e.MuDry, e.Taper);
                    pair.SetDynamicFriction(i, mu);
                    pair.SetStaticFriction(i, mu);
                    pair.SetBounciness(i, e.Restitution);

                    if (owner.captureLimit > 0)
                    {
                        lock (owner.capture)
                        {
                            if (owner.capture.Count < owner.captureLimit)
                                owner.capture.Add(new Vector4(z, mu, pair.GetDynamicFriction(i), pair.GetBounciness(i)));
                        }
                    }
                }

                Interlocked.Add(ref owner.contactPoints, n);
                if (watched)
                {
                    Interlocked.Add(ref owner.laneBallPoints, n);
                    Interlocked.Exchange(ref owner.watchedTouchedFlag, 1);
                }
            }
        }
    }
}
