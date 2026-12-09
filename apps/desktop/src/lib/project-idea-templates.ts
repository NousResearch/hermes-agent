// Fun starter ideas for the new-project dialog. Pills prefill IDEA.md; the set
// shown is a random handful from this pool (reshuffled on open / via the dice),
// so creating a project always feels a little playful. Pure content — edit
// freely, order doesn't matter.

export interface ProjectIdeaTemplate {
  emoji: string
  label: string
  idea: string
}

export const PROJECT_IDEA_TEMPLATES: ProjectIdeaTemplate[] = [
  {
    emoji: '🎮',
    label: 'Game jam',
    idea: 'A tiny browser game built in a weekend.\n\n- One core mechanic, juicy feedback\n- No build step — single HTML/JS file\n- Playable in under 60 seconds'
  },
  {
    emoji: '📚',
    label: 'Novel',
    idea: 'A novel-in-progress.\n\n- Track chapters, characters, and timeline\n- Daily word-count goal\n- Keep research notes beside the draft'
  },
  {
    emoji: '🤖',
    label: 'Discord bot',
    idea: 'A Discord bot for a small community.\n\n- Slash commands + a fun daily ritual\n- Lightweight persistence\n- Deploy somewhere free'
  },
  {
    emoji: '📊',
    label: 'Data viz',
    idea: 'An interactive visualization of a dataset I care about.\n\n- Pick the dataset and the one question it answers\n- Clean → chart → annotate\n- Shareable as a single page'
  },
  {
    emoji: '🎨',
    label: 'Generative art',
    idea: 'A generative art piece.\n\n- One algorithm, lots of seeds\n- Export high-res stills\n- A gallery of the best outputs'
  },
  {
    emoji: '🍳',
    label: 'Recipe box',
    idea: 'A personal recipe collection.\n\n- Searchable by ingredient and mood\n- Scale servings on the fly\n- Auto-build a shopping list'
  },
  {
    emoji: '🧪',
    label: 'Research log',
    idea: 'A research notebook for an open question.\n\n- Log experiments, results, and dead ends\n- Cite sources inline\n- Weekly synthesis of what I learned'
  },
  {
    emoji: '💸',
    label: 'Budget tracker',
    idea: 'A no-nonsense budget tracker.\n\n- Import transactions, tag them fast\n- Monthly burn vs. plan\n- One chart that tells the truth'
  },
  {
    emoji: '🌱',
    label: 'Habit tracker',
    idea: 'A habit tracker that actually sticks.\n\n- A handful of daily checkboxes\n- Streaks without guilt\n- A calm weekly review'
  },
  {
    emoji: '🗺️',
    label: 'Trip planner',
    idea: 'A trip planner for an upcoming adventure.\n\n- Day-by-day itinerary\n- Map of pins + notes\n- Packing + budget checklist'
  },
  {
    emoji: '🎵',
    label: 'Music toy',
    idea: 'A little music-making toy.\n\n- One instrument or sequencer\n- Web Audio, no installs\n- Record + share a loop'
  },
  {
    emoji: '🧩',
    label: 'Puzzle maker',
    idea: 'A generator for a puzzle I love.\n\n- Procedurally make solvable puzzles\n- Difficulty dial\n- Printable + playable'
  },
  {
    emoji: '📝',
    label: 'Digital garden',
    idea: 'A digital garden / personal wiki.\n\n- Atomic notes that link to each other\n- Grows over time, never "done"\n- Publish the public ones'
  },
  {
    emoji: '🛰️',
    label: 'API wrapper',
    idea: 'A clean wrapper around an API I keep reaching for.\n\n- Typed client + sensible defaults\n- One example per endpoint\n- Publish it'
  },
  {
    emoji: '🏋️',
    label: 'Workout plan',
    idea: 'A workout planner / logger.\n\n- Build a weekly split\n- Log sets fast on mobile\n- Track progress over months'
  },
  {
    emoji: '🧠',
    label: 'Flashcards',
    idea: 'A spaced-repetition flashcard app.\n\n- Quick card capture\n- Simple SM-2 scheduling\n- A daily review that fits in 5 minutes'
  },
  {
    emoji: '✍️',
    label: 'Screenplay',
    idea: 'A short screenplay.\n\n- Logline → beats → scenes\n- Proper format, distraction-free\n- A table read by the end'
  },
  {
    emoji: '🔭',
    label: 'Learn-by-building',
    idea: "A project to learn a thing I've been avoiding.\n\n- Smallest real thing that teaches it\n- Notes on every gotcha\n- A writeup when it works"
  }
]

export const PROJECT_IDEA_TEMPLATES_TR: ProjectIdeaTemplate[] = [
  {
    emoji: '🎮',
    label: 'Oyun etkinliği',
    idea: 'Bir hafta sonunda yapılmış küçük bir tarayıcı oyunu.\n\n- Tek temel mekanik, tok his veren geri bildirim\n- Derleme adımı yok — tek HTML/JS dosyası\n- 60 saniyeden kısa sürede oynanabilir'
  },
  {
    emoji: '📚',
    label: 'Roman',
    idea: 'Yazılmakta olan bir roman.\n\n- Bölümleri, karakterleri ve zaman çizelgesini izle\n- Günlük sözcük sayısı hedefi\n- Araştırma notlarını taslağın yanında tut'
  },
  {
    emoji: '🤖',
    label: 'Discord botu',
    idea: 'Küçük bir topluluk için bir Discord botu.\n\n- Eğik çizgi komutları ve eğlenceli bir günlük ritüel\n- Hafif kalıcılık\n- Ücretsiz bir yere dağıt'
  },
  {
    emoji: '📊',
    label: 'Veri görselleştirme',
    idea: 'Önemsediğim bir veri kümesinin etkileşimli görselleştirmesi.\n\n- Veri kümesini ve yanıtladığı tek soruyu seç\n- Temizle → grafik oluştur → açıklama ekle\n- Tek sayfa olarak paylaşılabilir'
  },
  {
    emoji: '🎨',
    label: 'Üretken sanat',
    idea: 'Üretken bir sanat eseri.\n\n- Tek bir algoritma, çok sayıda tohum\n- Yüksek çözünürlüklü hareketsiz görüntüler dışa aktar\n- En iyi çıktıların bir galerisi'
  },
  {
    emoji: '🍳',
    label: 'Tarif kutusu',
    idea: 'Kişisel bir tarif koleksiyonu.\n\n- Malzemeye ve ruh hâline göre aranabilir\n- Porsiyonları anında ölçekle\n- Otomatik alışveriş listesi oluştur'
  },
  {
    emoji: '🧪',
    label: 'Araştırma günlüğü',
    idea: 'Açık bir soru için bir araştırma defteri.\n\n- Deneyleri, sonuçları ve çıkmazları kaydet\n- Kaynakları satır içinde göster\n- Öğrendiklerinin haftalık sentezi'
  },
  {
    emoji: '💸',
    label: 'Bütçe izleyici',
    idea: 'Sade bir bütçe izleyici.\n\n- Harcamaları içe aktar, hızla etiketle\n- Aylık harcama hızı ve plan karşılaştırması\n- Gerçeği söyleyen tek bir grafik'
  },
  {
    emoji: '🌱',
    label: 'Alışkanlık izleyici',
    idea: 'Gerçekten sürdürülebilir bir alışkanlık izleyici.\n\n- Bir avuç günlük onay kutusu\n- Suçluluk duymadan seriler\n- Sakin bir haftalık gözden geçirme'
  },
  {
    emoji: '🗺️',
    label: 'Gezgin planlayıcı',
    idea: 'Yaklaşan bir macera için gezgin planlayıcı.\n\n- Gün gün güzergâh\n- Pinler ve notlarla harita\n- Paketleme ve bütçe denetim listesi'
  },
  {
    emoji: '🎵',
    label: 'Müzik oyuncağı',
    idea: 'Küçük bir müzik yapma oyuncağı.\n\n- Bir enstrüman veya dizici\n- Web Audio, kurulum yok\n- Bir döngüyü kaydet ve paylaş'
  },
  {
    emoji: '🧩',
    label: 'Bulmaca oluşturucu',
    idea: 'Sevdiğim bir bulmaca için bir oluşturucu.\n\n- Çözülebilir bulmacaları süreçsel olarak üret\n- Zorluk ayarı\n- Yazdırılabilir ve oynanabilir'
  },
  {
    emoji: '📝',
    label: 'Dijital bahçe',
    idea: 'Bir dijital bahçe / kişisel viki.\n\n- Birbirine bağlanan atomik notlar\n- Zamanla büyür, asla \\"bitmiş\\" olmaz\n- Herkese açık olanları yayımla'
  },
  {
    emoji: '🛰️',
    label: 'API sarmalayıcısı',
    idea: 'Sürekli kullandığım bir API’nin temiz bir sarmalayıcısı.\n\n- Tipli istemci ve akıllı varsayılanlar\n- Uç nokta başına bir örnek\n- Yayımla'
  },
  {
    emoji: '🏋️',
    label: 'Antrenman planı',
    idea: 'Bir antrenman planlayıcısı / günlüğü.\n\n- Haftalık bir bölünme oluştur\n- Setleri mobilde hızla kaydet\n- Aylar boyunca ilerlemeyi izle'
  },
  {
    emoji: '🧠',
    label: 'Bilgi kartları',
    idea: 'Aralıklı tekrarlı bir bilgi kartı uygulaması.\n\n- Hızlı kart yakalama\n- Basit SM-2 zamanlaması\n- 5 dakikaya sığan günlük bir tekrar'
  },
  {
    emoji: '✍️',
    label: 'Senaryo',
    idea: 'Kısa bir senaryo.\n\n- Tek cümlelik özet → vuruşlar → sahneler\n- Doğru biçim, dikkat dağıtmayan ortam\n- Sonunda bir masa okuması'
  },
  {
    emoji: '🔭',
    label: 'Yaparak öğren',
    idea: 'Kaçındığım bir şeyi öğrenmek için bir proje.\n\n- Onu öğreten en küçük gerçek şey\n- Her püf noktası üzerine notlar\n- Çalışınca bir yazı'
  }
]

// A shuffled slice of the pool — the pills shown at any moment.
export function randomIdeaTemplates(count = 6, locale?: string): ProjectIdeaTemplate[] {
  const pool = [...(locale === 'tr' ? PROJECT_IDEA_TEMPLATES_TR : PROJECT_IDEA_TEMPLATES)]

  for (let i = pool.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1))

    ;[pool[i], pool[j]] = [pool[j], pool[i]]
  }

  return pool.slice(0, Math.min(count, pool.length))
}
