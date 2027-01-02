---
sidebar_position: 4
title: "İlk Haftanız"
description: "Notları günlük özete dönüştürün, bir tercihi kaydedin ve planlar değiştiğinde bir ileti taslağı hazırlayın."
---

# İlk Haftanız

[Hızlı Başlangıç](./quickstart.mdx) bölümünü tamamladıktan sonra `hermes` ile bir sohbet açın. Aşağıdaki örnekleri deneyin, ardından kendi notlarınızla değiştirin. Bir takvime ya da e-posta hesabına bağlanmanız gerekmez.

## 1. Gününüzü planlayın

Şunu sohbete yapıştırın:

```text
Bu notlardan kısa bir günlük özet çıkar. Saati belli etkinlikleri sıraya koy,
sonra hâlâ doğrulamam gereken her şeyi listele. Yalnızca notları kullan.

- Pastayı 16:00'da al.
- Kütüphane kitaplarının öğlene kadar iade edilmesi gerekiyor.
- Akşam yemeği 19:00'da. Restoranın adresini hâlâ bekliyoruz.
```

**Özeti denetleyin:** Önce kütüphane, sonra pasta, sonra akşam yemeği gelir. Adres, doğrulanacak şeyler altında yer alır. Hermes bir adres önerirse, bu adresi hangi nottan aldığını göstermesini isteyin.

## 2. Bir sonraki sefer için tek bir tercih kaydedin

Sık sık yinelediğiniz bir şey düşünün; örneğin saatlerin nasıl yazılmasını sevdiğiniz. Köşeli parantez içindeki metni, saklamak istediğiniz bir tercihle değiştirin. Hiçbir şey kaydetmek istemiyorsanız bu adımı atlayın.

```text
Şu tek tercihi kullanıcı profilime kaydetmek için bellek aracını kullan:
[tercih ettiğim saat biçimi]
Köşeli parantezleri yerinde bıraktıysam, tercihi kaydetmek yerine bana sor.
```

**Kaydı denetleyin:** Hermes onay isterse, önce girdiyi okuyun. Yazma beklemedeyse `/memory pending` yazın ve saklamak istediğiniz girdinin kimliğiyle `/memory approve <id>` komutunu kullanın.

Standart bir kurulumda varsayılan profili kullanıyorsanız, `~/.hermes/memories/USER.md` dosyasını bir metin düzenleyicide açın. Hermes'ten tercihinizi yeniden kaydetmesini istemeden önce tercihinizi arayın. Farklı bir profil kullanıyorsanız ya da girdiyi bulamıyorsanız, [Sade Dille Bellek](./memory-explained.md) sayfasına bakın.

## 3. Arkadaşlarınıza bir plan değişikliğini bildirin

`/new` ile yeni bir sohbet başlatın. Neyin değiştiğini Hermes'in tahmin etmek zorunda kalmaması için güncellenmiş ayrıntıları yapıştırın.

```text
Akşam yemeği grubumuz için kısa bir ileti taslağı hazırla. Gönderme.
Akşam yemeği 19:00'dan 19:30'a alındı; yer 12 Willow Lane.
Yeni saat uymuyorsa insanlardan yanıt vermelerini iste.
```

**Taslağı denetleyin:** Arkadaşlarınız nerede ve ne zaman buluşacaklarını ve kimin yanıt vermesi gerektiğini anlayabiliyor mu? Bir saat biçimi kaydettiyseniz, Hermes'in yeni saati nasıl yazdığını denetleyin. Grup sohbetine kopyalamadan önce daha kısa bir sürüm isteyebilirsiniz.
