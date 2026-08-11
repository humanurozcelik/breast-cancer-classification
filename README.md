Meme Kanseri Teşhisi
Projenin Amacı

Bu proje, biyomedikal mühendisliği perspektifiyle dijitalleştirilmiş klinik hücre çekirdeği verilerinden elde edilen sayısal özellikleri (yarıçap, pürüzsüzlük, çevre, alan vb.) kullanarak, tümörlerin İyi Huylu veya Kötü Huylu olduğunu tahmin eden uçtan uca bir makine öğrenmesi iş akışını sunmaktadır.
Veri Seti Açıklaması

Projeye konu olan veri seti, scikit-learn kütüphanesi içerisinde yer alan açık kaynaklı Breast Cancer Wisconsin (Diagnostic) veri setidir.

    Satır Sayısı: 569 hasta örneği

    Sütun Sayısı: 30 bağımsız sayısal özellik ve 1 hedef değişken (target)

    Problem Türü: İkili Sınıflandırma (Binary Classification)

Kurulum ve Çalıştırma Adımları

Projeyi kendi bilgisayarınızda çalıştırmak için aşağıdaki adımları izleyin:

    Bu repository'yi bilgisayarınıza indirin veya klonlayın.

    Gerekli kütüphaneleri yüklemek için terminalinizde şu komutu çalıştırın: pip install -r requirements.txt

    Ana Python dosyasını çalıştırarak veri ön işleme, model eğitimi ve SHAP analizini başlatın: python breast_cancer_classification.py

 Sonuç ve Değerlendirme

Uygulanan veri ön işleme  ve öznitelik seçimi adımlarının ardından eğitilen modeller arasında Lojistik Regresyon, Grid Search ile optimize edilerek en iyi performansı göstermiştir. Modelin hiç görmediği test seti üzerindeki performansı %98 Accuracy ve %98 F1-Score olarak ölçülmüştür.

SHAP (SHapley Additive exPlanations) ile yapılan açıklanabilirlik analizinde, modelin tahmin yaparken en çok worst area ve worst concave points özelliklerini dikkate aldığı görülmüştür. Bu durum, onkolojik parametrelerle ve tıbbi literatürle doğrudan örtüşmektedir. Aşağıdaki grafikte özelliklerin model kararlarına olan etkisi incelenebilir:
