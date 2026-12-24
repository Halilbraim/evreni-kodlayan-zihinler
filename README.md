# Evreni Kodlayan Zihinler — Matematik ve Fiziğin Mimarları

> **Minds That Coded the Universe** — Pisagor'dan Feynman'a, matematik ve fiziğin evrensel dilini kuran **20 büyük bilim insanı** ile üç boyutlu renkli büstler, etkileşimli kozmik sahne ve özgün dillerinde seslendirmeler eşliğinde sinematik bir web sergisi.

🌐 **Canlı Demo / Live Site:** https://halilbraim.github.io/evreni-kodlayan-zihinler/

---

## Öne Çıkan Özellikler (Features)

- **20 Büyük Bilim İnsanı (20 Great Minds):** Pisagor, Öklid, Arşimet, El-Hârizmî, İbnü'l-Heysem, Galileo, Kepler, Pascal, Newton, Euler, Laplace, Gauss, Faraday, Maxwell, Tesla, Marie Curie, Einstein, Ramanujan, Alan Turing ve Richard Feynman.
- **3B Renklendirilmiş Büstler (3D Colorized Relief Busts):** Three.js tabanlı özel gölgelendiriciler, derinlik (`depth`) ve yüzey normal (`normal`) haritalarıyla her bilim insanı için ışıkla etkileşen üç boyutlu büstler.
- **8+ Özgün Dil Seslendirmesi (Original-Language Audio):** Yunanca, Arapça, İtalyanca, Almanca (DE/CH), Fransızca, İngilizce (UK/US/IN) ve Sırpça özgün alıntı seslendirmeleri.
- **Etkileşimli Kozmos ve Akıcı Kaydırma (Interactive Cosmos):** WebGL parçacık/yıldız alanı, GSAP + Lenis tabanlı sinematik kaydırma deneyimi ve her bilim insanına özel renk atmosferi.

---

## Yerel Çalıştırma (Local Development)

```bash
# Bağımlılıkları yükle / Install dependencies
npm install

# Geliştirme sunucusunu başlat / Start dev server
npm run dev

# Üretim derlemesi oluştur / Build for production
npm run build

# Üretim derlemesini önizle / Preview production build
npm run preview
```

---

## Teknoloji Yığını (Tech Stack)

- **Vite 6** (relative `base: './'` — localhost ve GitHub Pages alt yolları ile tam uyumlu)
- **Three.js** (WebGL 3B büstler, normal/derinlik haritaları ve kozmik sahne)
- **GSAP & Lenis** (akıcı kaydırma ve koreografili geçişler)
- **GitHub Actions + GitHub Pages** (`.github/workflows/deploy.yml` ile `main` dalına her push'ta otomatik yayın)

---

## Portre Kaynakları (Image Sources)

- **Öklid:** Justus van Gent, 1474 ([Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Euklid.jpg))
- **Arşimet:** Giuseppe Nogari'ye atfedilir ([Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Giuseppe_Nogari_%28attrib.%29_-_Archimedes.jpg))
- **İbnü'l-Heysem:** tarihî portre ([Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Ibn_Al-Haytham_portrait.jpg))
- **Gauss, Maxwell, Curie, Feynman:** Wikimedia Commons'taki portrelerden işlendi
- **Laplace, Faraday, Tesla, Einstein, Ramanujan, Turing:** yapay zekâ ile üretilmiş büst görselleri

Bütün portreler renklendirilip derinlik ve normal haritalarıyla işlendi. Seslendirmeler sentetiktir; bilim insanlarının gerçek ses kayıtları değildir.

## Lisans

Kod [MIT](LICENSE) lisanslıdır. Portrelerin hakları kendi kaynaklarına tabidir.
