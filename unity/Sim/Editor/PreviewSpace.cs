using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace ExeudVR.BowlingSim.EditorTools
{
    /// <summary>An isolated space: every world is an Editor preview scene with its own physics scene.</summary>
    public sealed class PreviewSpace : ISimSpace
    {
        public bool Isolated => true;
        public Scene Create() => EditorSceneManager.NewPreviewScene();
        public PhysicsScene PhysicsOf(Scene scene) => scene.GetPhysicsScene();
        public void Close(Scene scene) => EditorSceneManager.ClosePreviewScene(scene);
    }
}
