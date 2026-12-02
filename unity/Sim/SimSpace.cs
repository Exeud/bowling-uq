using UnityEngine;
using UnityEngine.SceneManagement;

namespace ExeudVR.BowlingSim
{
    /// <summary>
    /// Where a trial's bodies live and which physics scene steps them.
    ///
    /// PhysX enhanced determinism is only guaranteed for a freshly created scene: in a long-lived
    /// scene, internal state left by earlier trials (pair and contact caches, solver ordering)
    /// changes results at the last bit, which pin chaos then amplifies (assessment F12). An
    /// <see cref="Isolated"/> space therefore gives every trial its own new physics scene, into
    /// which the lane's static colliders are cloned. The Editor supplies preview scenes; play mode
    /// could supply scenes created with LocalPhysicsMode.Physics3D.
    /// </summary>
    public interface ISimSpace
    {
        /// <summary>True when every world gets a fresh physics scene (statics are cloned into it).</summary>
        bool Isolated { get; }
        Scene Create();
        PhysicsScene PhysicsOf(Scene scene);
        void Close(Scene scene);
    }

    /// <summary>
    /// The open scene and the default physics scene. Visible in the Scene view, but not
    /// history-independent; for watching throws, not for data.
    /// </summary>
    public sealed class DefaultSpace : ISimSpace
    {
        public bool Isolated => false;
        public Scene Create() => SceneManager.GetActiveScene();
        public PhysicsScene PhysicsOf(Scene scene) => Physics.defaultPhysicsScene;
        public void Close(Scene scene) { }
    }
}
