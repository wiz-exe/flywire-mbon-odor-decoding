# Pilot 89 · Figür 2’nin yeni bloklarda doğrulanması

**Tek birincil ölçüt** aynı fiziksel donör sunumlarında Pilot 51 kimyasal girdi okuyucusunun dengeli doğruluğu eksi Pilot 53 hedef ateşleme okuyucusunun dengeli doğruluğudur. Öngörü, farkın pozitif olmasıdır. İki taraflı eşlenmiş %95 güven aralığının alt sınırı sıfırın üzerindeyse Figür 2 doğrulama ölçütü karşılanır. Pilot 54’ün yayıma temel oluşturan tahmini ve yeni tahmin ayrı satırlarda verilecek. Veri miktarı ve başarı kuralı, yeni sunumlar puanlanmadan sabittir. [Pilot 54 yöntemi](../pilot_54/PLAN.md)

## Örneklem, dış olaylar ve ağ

FlyWire v783 modelinde **6.144 yeni bağımsız alıcı/donör bloğu** kullan. Her blokta aynı iki taraflı A/DM1 ve B/VA2 alıcı kokularını 125, 250 ve 375 ms süreleriyle uygula. Her altı alıcı koşulunda, koku başlangıcından 375 ms sonra o bloktaki bağımsız A ve B donörünün ilgili süredeki 96 MBON durumunu ayrı ayrı aktar. Pilot 54’ün yerel yeniden oynatmasında alıcının kaydedilmiş dış girdileri kullanılır. 96 MBON’un aktarılmış durumdaki ateşlemeleri, ortak MBON dışı alıcı girdisiyle birlikte aynı 96 hedefe iletilir. Alıcının kendi durumu geri verildiğinde doğal ateşlemeler yeniden üretilerek doğrulanır. Kendi durum kontrolleri doğruluk paydasına girmez. Plan 36.864 alıcı/donör çifti, her bir donör sınıfında 36.864 ve toplam **73.728 tek sunum** içerir. Üç okuyucu birebir aynı sunumları değerlendirir.

| İşlem | Dondurulan tohum ve çekiliş |
| --- | --- |
| Alıcı koku olayları | 2027021901, blok 1–6144, akış 1 |
| Bağımsız donör koku olayları | 2027021902, blok 1–6144, akış 1 |
| Eşlenmiş tam blok güven aralıkları | 2027021903, NumPy default_rng, 10.000 çekiliş |

Pilot 36’daki gibi her rolün olayları NumPy SeedSequence([rol tohumu, blok, 1]) ile başlar. 0,1 ms adımlarda reseptör başına 50 Hz kullanılır. A/B kimlikleri, antenlerdeki eş sıralar ve süreler bir blok içindeki aynı zaman çiziminden türetilir. Alıcı ve donör için ayrı zaman çizilir. Kaynak ve önceki sonuç dosyaları korunur. Önceki protokoller, planlar, tohum listeleri, manifestler ve geçmiş pilot kodları yeni tohumların kullanımı açısından taranır. İki rolün fiziksel ORN akış özetleri, daha önceki karşılaştırılabilir akışlarla ve birbirleriyle çakışma açısından kontrol edilir. [Tohum ve beklenen fiziksel olay özetleri](seeds.csv) · [Bağımsızlık denetimi](seed_audit.json)

## Hücreler, özellikler ve karar

Sayım [500, 625) ms’de yapılır. Hedefe ulaşan işaretli kimyasal girdide her hedef için gelen dış ve MBON kaynaklı doğrudan kimyasal sinaps sayıları, kaynak hücrenin işaretiyle toplanır. Sabit 1,8 ms gecikme nedeniyle kaynak salımlarının sayım aralığı [498,2, 623,2) ms’dir. Kaynak MBON kontrolünde bu aralıkta 96 kaynak hücrenin ham ateşleme sayıları kullanılır. Hedef ateşleme okuyucusu [500, 625) ms’de 96 hedefin kendi yaydığı ateşlemeleri gecikme eklemeden sayar. Model, hücre sırası ve ağırlıklar önceki çalışmadan alınarak özet değerleriyle kilitlenir. [Hedefler](../pilot_36/targets.csv) · [Kaynak MBON’lar](../pilot_36/mbons.csv)

| Okuyucu | Dondurulmuş tek sunum kuralı |
| --- | --- |
| Hedefe gelen tüm işaretli kimyasal girdi | Pilot 51’in 96 hücre sırası, eğitim merkezi, ölçeği, katsayıları ve sabit terimi. Pilot 38’de öğrenilmiş logitte eşik 0 (A olasılığı 0,5). |
| Hedef ateşlemeleri | Pilot 53’ün aynı hedef sırası, kendi eğitim merkezi, ölçeği, katsayıları ve sabit terimi. Pilot 38’de öğrenilmiş logitte eşik 0 (A olasılığı 0,5). |
| Kaynak MBON | Pilot 49’un ham varış katsayıları, sabit terim 0 ve Pilot 50’nin kaynak eşiği −0,11287405051600446. |

Puan özgün eşikten yüksekse A, düşükse B kararı ver. Eşiğe mutlak uzaklığı en fazla 10⁻¹⁰ olan sunuma yarım doğru yaz. Sessiz sunumlar dâhil tüm sunumlar paydada tutulur. Yeni veride okuyucu eğitimi, ölçek ayarı veya eşik seçimi yapılmaz. Doğru koku, fiziksel donörün A/B kimliğidir.

## Tahmin ve Figür 2

Her blok ve okuyucu için her donör sınıfında altı koşulun doğru oranını hesapla. İki sınıfın eşit ağırlıklı ortalaması blok dengeli doğruluğudur. Önce kimyasal girdi ile ateşleme arasındaki eşlenmiş blok farkını al, sonra 6.144 blokta ortala. Aynı 6.144 tam bloğu yerine koyarak 10.000 kez yeniden örnekle. Her seçilen bloğun iki donörü, altı alıcı koşulu ve tüm okuyucu sonuçları birlikte kalır. %2,5 ve %97,5 yüzdeliklerini raporla. Etki birimi yüzde puandır.

Her üç okuyucu için mutlak dengeli doğruluğu, doğru sayısını ve A ile B sınıflarındaki başarıyı ver. Altı koşul ve sınıflar dengeli olduğundan toplam doğru kredisi / 73.728, mutlak dengeli doğruluğa eşittir. Bu ek tahminleri ve şekil için mutlak doğruluk aralıklarını noktasal %95 olarak sakla. Figür 2 üst panelde kaynak MBON, hedefe gelen girdi ve hedef ateşlemelerini, alt panelde tek birincil farkı ve güven aralığını gösterecek. Önceki sonuç ile doğrulama ayrı kohortlar olarak sunulacak. Sonucun işareti veya ölçütü karşılayıp karşılamaması raporlama kararını değiştirmez.
