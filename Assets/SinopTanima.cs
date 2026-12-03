using System.Collections;
using System.IO;
using UnityEngine;
using UnityEngine.Networking;
using UnityEngine.UI;
using TensorFlowLite;

#if UNITY_ANDROID
using UnityEngine.Android;
#endif

public class SinopTanima : MonoBehaviour
{
    [Header("UI")]
    public Text sonucMetni;
    public RawImage kameraEkrani;

    [Header("Ayarlar")]
    [Range(0f, 1f)] public float guvenEsigi = 0.60f;

    private const string ModelDosyaAdi = "test_model.tflite";
    private const int GirisBoyutu = 224;

    private readonly string[] siniflar = { "Mouse", "Kulaklik", "Kitap" };

    private WebCamTexture webCam;
    private Interpreter interpreter;
    private RenderTexture kucukRT;

    private float[,,,] inputBuffer = new float[1, GirisBoyutu, GirisBoyutu, 3];
    private float[] outputBuffer;

    private bool modelHazir = false;
    private bool kameraBaslatildi = false;

    void Start()
    {
        outputBuffer = new float[siniflar.Length];

        if (sonucMetni != null)
            sonucMetni.text = "Yukleniyor...";

        // 224x224 küçültme için kullanılacak RenderTexture (bir kez oluşturulur)
        kucukRT = new RenderTexture(GirisBoyutu, GirisBoyutu, 0, RenderTextureFormat.ARGB32);
        kucukRT.Create();

        // Modeli StreamingAssets'ten oku (Android için UnityWebRequest şart)
        StartCoroutine(ModeliYukle());

        // Kamerayı başlat (Android'de önce izin kontrolü)
#if UNITY_ANDROID && !UNITY_EDITOR
        if (!Permission.HasUserAuthorizedPermission(Permission.Camera))
        {
            Permission.RequestUserPermission(Permission.Camera);
            StartCoroutine(IzinBekleVeKameraBaslat());
        }
        else
        {
            KameraBaslat();
        }
#else
        KameraBaslat();
#endif
    }

#if UNITY_ANDROID && !UNITY_EDITOR
    private IEnumerator IzinBekleVeKameraBaslat()
    {
        // Kullanıcı izin verene kadar bekle
        while (!Permission.HasUserAuthorizedPermission(Permission.Camera))
            yield return new WaitForSeconds(0.25f);

        KameraBaslat();
    }
#endif

    private void KameraBaslat()
    {
        if (kameraBaslatildi) return;

        if (WebCamTexture.devices.Length == 0)
        {
            if (sonucMetni != null) sonucMetni.text = "Kamera bulunamadi!";
            return;
        }

        webCam = new WebCamTexture(WebCamTexture.devices[0].name, 640, 480, 30);
        kameraEkrani.texture = webCam;
        webCam.Play();
        kameraBaslatildi = true;
    }

    private IEnumerator ModeliYukle()
    {
        string yol = Path.Combine(Application.streamingAssetsPath, ModelDosyaAdi);

        using (UnityWebRequest istek = UnityWebRequest.Get(yol))
        {
            yield return istek.SendWebRequest();

            if (istek.result != UnityWebRequest.Result.Success)
            {
                Debug.LogError("Model yuklenemedi: " + istek.error);
                if (sonucMetni != null) sonucMetni.text = "Model yuklenemedi!";
                yield break;
            }

            byte[] modelBytes = istek.downloadHandler.data;

            var options = new InterpreterOptions();
            interpreter = new Interpreter(modelBytes, options);
            interpreter.ResizeInputTensor(0, new int[] { 1, GirisBoyutu, GirisBoyutu, 3 });
            interpreter.AllocateTensors();

            modelHazir = true;
            Debug.Log("Model basariyla yuklendi.");
        }
    }

    void Update()
    {
        if (!modelHazir || webCam == null || !webCam.isPlaying)
            return;

        // Kameradan yeni bir kare geldiğinde modeli çalıştır
        if (webCam.didUpdateThisFrame)
        {
            RunModel();
        }
    }

    private void RunModel()
    {
        Texture2D kucukTexture = null;
        RenderTexture oncekiAktif = RenderTexture.active;

        try
        {
            // 1) WebCamTexture -> 224x224 RenderTexture (GetPixels yerine Blit kullanılır)
            Graphics.Blit(webCam, kucukRT);

            // 2) RenderTexture -> Texture2D (ReadPixels)
            RenderTexture.active = kucukRT;
            kucukTexture = new Texture2D(GirisBoyutu, GirisBoyutu, TextureFormat.RGB24, false);
            kucukTexture.ReadPixels(new Rect(0, 0, GirisBoyutu, GirisBoyutu), 0, 0);
            kucukTexture.Apply();

            // 3) Pikselleri 0-1 arasına normalize ederek inputBuffer'a aktar
            Color32[] pikseller = kucukTexture.GetPixels32();

            for (int y = 0; y < GirisBoyutu; y++)
            {
                // Unity'de piksel satırları alttan başlar, model üstten bekler -> Y ekseni çevrilir
                int flippedY = (GirisBoyutu - 1) - y;

                for (int x = 0; x < GirisBoyutu; x++)
                {
                    Color32 p = pikseller[flippedY * GirisBoyutu + x];

                    inputBuffer[0, y, x, 0] = p.r / 255f;
                    inputBuffer[0, y, x, 1] = p.g / 255f;
                    inputBuffer[0, y, x, 2] = p.b / 255f;
                }
            }

            // 4) Modeli çalıştır
            interpreter.SetInputTensorData(0, inputBuffer);
            interpreter.Invoke();
            interpreter.GetOutputTensorData(0, outputBuffer);

            // 5) En yüksek ihtimali bul
            int enIyiIndex = 0;
            float enIyiDeger = outputBuffer[0];

            for (int i = 1; i < outputBuffer.Length; i++)
            {
                if (outputBuffer[i] > enIyiDeger)
                {
                    enIyiDeger = outputBuffer[i];
                    enIyiIndex = i;
                }
            }

            // 6) Sonucu yazdır
            if (sonucMetni != null)
            {
                if (enIyiDeger > guvenEsigi && enIyiIndex < siniflar.Length)
                {
                    sonucMetni.text = siniflar[enIyiIndex] + " (%" + (enIyiDeger * 100f).ToString("F0") + ")";
                }
                else
                {
                    sonucMetni.text = "Aranıyor...";
                }
            }
        }
        catch (System.Exception e)
        {
            Debug.LogError("RunModel hatasi: " + e.Message);
        }
        finally
        {
            RenderTexture.active = oncekiAktif;

            // Bellek sızıntısını önlemek için her frame sonunda Texture2D yok edilir
            if (kucukTexture != null)
                Destroy(kucukTexture);
        }
    }

    void OnDestroy()
    {
        if (webCam != null)
        {
            if (webCam.isPlaying) webCam.Stop();
            Destroy(webCam);
            webCam = null;
        }

        if (interpreter != null)
        {
            interpreter.Dispose();
            interpreter = null;
        }

        if (kucukRT != null)
        {
            kucukRT.Release();
            Destroy(kucukRT);
            kucukRT = null;
        }
    }
}