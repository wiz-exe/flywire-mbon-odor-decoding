# Pilot 91 · Tarihsel kimyasal girdi ve hedef ateşleme okuyucularının eşlenmiş sıralaması

**Tek birincil ölçüt**, aynı alıcıda fiziksel A donörünü B donöründen yüksek sıralama oranında Pilot 48 kimyasal girdi okuyucusu eksi Pilot 46 hedef ateşleme okuyucusudur. Öngörü, 500–625 ms’de kimyasal girdi okuyucusunun daha yüksek bir oran vermesidir. Eşlenmiş iki taraflı %95 güven aralığının alt sınırı sıfırı aşarsa tarihsel farkın yönü desteklenir. Üst sınır sıfırın altındaysa ters yön desteklenir. Sıfırı içeren aralık yönü açık bırakır. İki kohortun büyüklük tahminleri ayrı satırlarda verilecek.

Bu plan Pilot 89 arşivine tarihsel hedef ateşleme okuyucusu uygulanmadan kaydedilir. Pilot 48’in Pilot 40/41 bloklarındaki +11,34 yüzde puanlık farkı ve Pilot 90’da aynı yeni arşiv için hesaplanan kimyasal sıralama (22.763 doğru, 0 eşit, 36.864 çift) önceden bilinmektedir. Pilot 89, 90 ve 91 **aynı 6.144 bloğu** kullanır. Pilot 89’daki Figür 2 sonucu sabit eşikli, tek-sunum okuyucularına aittir. Burada iki tarihsel okuyucu eşlenmiş donörleri sıralayacaktır. [Pilot 48](../pilot_48/README.md) · [Pilot 89](../pilot_89/README.md) · [Pilot 90](../pilot_90/README.md)

## Özgün okuyucular ve doğrulanacak girdiler

FlyWire v783’te Pilot 38’de seçilmiş aynı 96 hedefin özgün sıralı kök kimliklerini ve model indislerini kullan. İki okuyucu da Pilot 38’in 6.144 eğitim bloğunda fiziksel A eksi B donör farklarından öğrenilmiş, sabit terimi sıfır olan doğrusal okuyucudur. Özgün ham katsayılar eğitim katsayılarının hücre başına ölçeklere bölümüdür. Ağırlıklar sabit tutulur.

| Okuyucu | Her donör için 96 hücre boyunca girdi | Katsayılar ve birimler |
| --- | --- | --- |
| Pilot 48 · kimyasal girdi | Hedeflere [500,625) ms’de varan bütün doğrudan kimyasal olayların bağlantıdaki sinaps sayısı ve verici işaretiyle ağırlıklı toplamı. 0,1 ms adımlarla emisyon [4982,6232), gecikme 18 adım. Eşik ve refrakter kapısından önce ölçülür. | `all_signed` tam sayıları ve `input_reader.npz/raw_coef`. Bir işaretli sinaps birimi 0,275 mV. Eğitim cezası 0,00001. |
| Pilot 46 · hedef ateşlemesi | Aynı hedeflerin [500,625) ms’de yaydığı ham ateşleme sayıları. Emisyon [5000,6250), zaman kayması sıfır. | `target_counts` tam sayıları ve `donor_reader.npz/raw_coef`. Eğitim cezası 10. |

Özgün okuyucu dosyalarını eğitim kilitleriyle, hedef sırasını v783 kök kimlikleri ve sayım arşiviyle karşılaştır. Hücre başına ölçekleri, eğitim katsayılarını ve ham katsayıları kaydet. Tarihsel Pilot 40/41 sayımlarını ve aralığını Pilot 48 arşivinden doğrula. [Hedef listesi](../pilot_38/targets.csv) · [Pilot 48 ağırlıkları](../pilot_48/input_reader.npz) · [Pilot 46 ağırlıkları](../pilot_46/donor_reader.npz) · [Özgün karar kuralı](../pilot_48/PLAN.md)

## Çiftler ve puanlama

Pilot 89’un bütün 73.728 donör sunumunu, blok, alıcı kokusu (A/B), koku süresi (125/250/375 ms) ve **fiziksel donör kimliği** ile sırala. Her bloktaki altı alıcı koşulunun her birinde iki fiziksel donörü eşle. Böylece 36.864 çift elde edilir. Kendi durumunu geri yükleme kontrolleri bu paydanın dışındadır.

Özgün Pilot 48 hesabında olduğu gibi her okuyucu için önce 96 hücrenin tam sayı A eksi B özellik farkını al, ardından okuyucunun ham katsayılarıyla çarp. Bu farkı iki ayrı donör puanının farkıyla ve sınıf kararıyla karşılaştır. İki okuyucuda da mutlak puana eşik uygulanmaz. Donör sıralaması için fark +10⁻¹⁰’dan büyükse 1, −10⁻¹⁰’dan küçükse 0, iki sınır dahil aradaysa ½ kredi ver. Sessiz ve eşit çiftler paydada kalır. Kimyasal okuyucunun girdilerindeki ortak MBON dışı bileşenin her çiftte iptalini ve 36.864 kimyasal kredinin Pilot 90 ile eşleşmesini kontrol et.

## Eşlenmiş belirsizlik ve raporlama

Her blokta önce altı alıcı koşuluna eşit (1/6) ağırlık vererek iki sıralama oranını ve kimyasal eksi ateşleme farkını hesapla. Sonra 6.144 blok üzerinde ortala. NumPy `default_rng(2027022103)` ile 10.000 kez yerine koyarak 6.144 **tam blok** seç. Her çekilişte iki okuyucuyu, aynı iki donörü ve altı koşulu birlikte taşı. Farkı aynı çekilişte hesapla ve %2,5 ile %97,5 yüzdeliklerini al. Genel eşlenmiş fark tek birincil sonuçtur. İki mutlak oran, koşul sonuçları, eşit çiftler ve yalnız bir okuyucunun doğru sıraladığı çift sayıları betimleyicidir. Tarihsel aralık kendi özgün tohumuyla ve Pilot 40/41 ayrı ayrı yeniden örneklenerek hesaplanmıştır.

Yeni sonucu yönüne bakılmaksızın kaydet. Rapor, pilotlar arası ortak kohortu ve önceden bilinen kimyasal sonucu açıklayacak. Tarihsel ve yeni oranlar, çift bazında puanlar, blok sonuçları, belirsizlik aralıkları ve yeniden çalıştırma komutu `results/pilot_91` içinde saklanacak.
