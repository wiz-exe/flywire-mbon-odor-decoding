# Pilot 90 · Donör kokusunu sıralamada blok içi eşlemenin katkısı

**Tek birincil ölçüt**, Pilot 51’in sabit kimyasal girdi puanında aynı bloktaki A/B donör sıralama oranı eksi alıcı koşulu aynı olan farklı bloklardaki A/B sıralama oranıdır. Pozitif fark için öngörü, ortak alıcı geçmişinin donörler arasındaki küçük puan farkını ayırt etmeyi kolaylaştırmasıdır. Eşlenmiş iki taraflı %95 güven aralığının alt sınırı sıfırın üzerindeyse avantaj desteklenir. Üst sınır sıfırın altındaysa ters yön desteklenir. Sıfırı içeren aralıkta yön açık kalır.

Bu plan Pilot 90 sıralama sonuçları hesaplanmadan kaydedilir. Pilot 89’un yayımlanmış tek-sunum karşılaştırması ve Pilot 49’un tarihsel eşlenmiş sıralama sonucu önceden bilinmektedir. Pilot 90, Pilot 89’un arşivinde ayrı bir soruyu sınar. [Pilot 89 doğrulaması](../pilot_89/README.md) · [Tarihsel sıralama](../pilot_49/README.md)

## Arşiv ve sabit puanlar

FlyWire v783 Pilot 89 arşivinin **6.144 tam bloğunu**, her blokta üç süreyi (125, 250, 375 ms), iki alıcı kokusunu (A, B) ve iki fiziksel donörü (A, B) kullan. Blok ve alıcı koşulu başına iki, toplam 73.728 sunum vardır. Puanlanan pencere koku başlangıcına göre [500, 625) ms’dir. Her okuyucu, 96 hedefin her birine gelen tüm doğrudan işaretli kimyasal girdiyi (`all_signed`) kullanır. Arşivin hücre sırası, kimlikleri, kaynak dosyaları, puanlar ve özgün eşikler sağlama toplamlarıyla denetlenir.

- **Birincil okuyucu (Pilot 51).** Pilot 89’da arşivlenmiş sürekli kimyasal logit puanlarını tam hassasiyetle geri oku. Pilot 51’in dondurulmuş merkezi, ölçeği, katsayıları ve sabit terimiyle puanları arşiv özelliklerinden yeniden hesaplayıp aynı kararları verdiğini doğrula. Özgün logit eşiği 0’dır (olasılık 0,5).
- **Tarihsel karşılaştırma okuyucusu (Pilot 48).** Pilot 49’da kullanılan Pilot 48 ağırlıklarını her sunumun `all_signed` vektörüne uygula. Ham puan, girdi ile ham katsayıların iç çarpımıdır. Sabit terim 0’dır. Tek sunum için Pilot 50’nin bu okuyucuya ait sabit kimyasal eşiği 15300,142874018587’dir. Pilot 49’un önceki %61,15’i aynı alıcının iki donörünü sıralama oranıdır. Blok içi ortak MBON dışı girdinin puan farkından düştüğünü arşivin `mbon_signed` bileşeniyle kontrol et. Bloklar arası ve tek-sunum ölçümleri de tam girdinin aynı mutlak puanlarını kullanır. [Okuyucu](../pilot_48/input_reader.npz) · [Eşik kalibrasyonu](../pilot_50/threshold_audit.json)

Her okuyucu için bir sunuma ait tek bir sürekli puan üç ölçümde de kullanılır. Yüksek puan fiziksel A donörünü gösterir. Koşula göre merkezleme, puan veya eşik ayarı yapılmaz.

## Üç ölçüm ve paydalar

Her fiziksel koşulu ayrı hesapla. A ve B donörlerinin puan farkı 10⁻¹⁰’dan büyükse karşılaştırma 1, −10⁻¹⁰’dan küçükse 0, aradaysa (iki sınır dahil) ½ kredi alır.

1. **Aynı blok.** Her koşulda aynı bloktaki A ve B donörlerini karşılaştır. Koşul başına 6.144, toplam 36.864 donör çifti vardır.
2. **Farklı blok.** Aynı fiziksel koşul içinde her A donörünü, özgün blok kimliği farklı olan her B donörüyle karşılaştır. Alt örnek çekmeden tüm sıralı blok çiftlerini kullan. Koşul başına 6.144 × 6.143 = 37.742.592, toplam 226.455.552 karşılaştırma vardır. Gözlem ve yeniden örnekleme birimi bağımsız alıcı/donör bloğudur.
3. **Tek sunum.** Aynı puanı özgün sabit eşikle karşılaştır. A için eşik üstü, B için eşik altı doğru kabul edilir. Eşiğe 10⁻¹⁰ veya daha yakın puan ½ kredi alır. İki donör sınıfının doğru oranlarını eşit ağırlıkla ortala. Her sınıfta 36.864 sunum vardır. Pilot 51 sonucu ve tekil kararları Pilot 89’un arşiviyle eşleşmelidir.

Her okuyucunun üç ölçümünü ve ilk iki oran arasındaki farkını altı koşula eşit ağırlık vererek raporla. Oranları yüzde, farkları yüzde puan cinsinden göster. Pilot 48 aynı kuralı kullanan ikincil tarihsel karşılaştırmadır. Eski %61,15 ile kıyaslanacak nicelik, bu okuyucunun **blok içi sıralama oranıdır**.

## Belirsizlik ve denetim

NumPy `default_rng(2027022003)` ile 10.000 kez 6.144 tam bloğu yerine koyarak çek. Her blok içindeki altı koşulu, iki donörü ve iki okuyucuyu birlikte tut. Bir özgün bloğun çekilişteki sayısı wᵢ ise aynı blok ve tek-sunum için ağırlık wᵢ, farklı blok çiftinde i ≠ j için wᵢwⱼ kullanılır. Aynı özgün bloğun farklı kopyaları bloklar arası çift oluşturmaz. Bir çekilişte farklı bloklar paydası (Σwᵢ)² − Σwᵢ² olur. Yalnız bir özgün blok kaldığı için bu payda sıfırsa bütün çekilişi yeniden yap ve sayısını kaydet. Farkı her çekilişte iki orandan hesapla. Yüzde 2,5 ve 97,5 yüzdeliklerini güven sınırı olarak ver. Birincil aralık genel Pilot 51 farkınındır. Diğer aralıklar noktasaldır.

Bloklar arası sıralama hesabını gerçek puanlarda ayrı bir doğrudan karşılaştırmayla denetle. Fiziksel koşul bazında sayıları, eşitlikleri, her bloğun katkısını, eşlenmiş çekilişleri ve yeniden çalıştırma komutunu sakla. Sonuçları yönüne bakılmaksızın Pilot 90 altında raporla. Dondurulmuş kaynaklar ve arşiv başka bir pilotun sonucunu değiştirmeden okunur.
