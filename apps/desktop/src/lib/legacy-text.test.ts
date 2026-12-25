import { expect, it } from 'vitest'

import { decodeLegacyText } from './legacy-text'

it.each([
  ['windows-1250', '4e617a7769736b6f3b4d696173746f0aa3756b61737a20af616b3ba3f3649f0a57f36a63696b3b4b72616bf3770a', 'Nazwisko;Miasto\nŁukasz Żak;Łódź\nWójcik;Kraków\n'],
  ['windows-1251', 'cff0b3e7e2e8f9e53bccb3f1f2ee0acaeee2e0ebe5edeaee3bcae8bfe20a', 'Прізвище;Місто\nКоваленко;Київ\n'],
  ['windows-1252', '4e6f6d3b56696c6c650a48e96ce86e65204c6566e87672653b4f726ce9616e730a4672616ee76f69733b426573616ee76f6e0a', 'Nom;Ville\nHélène Lefèvre;Orléans\nFrançois;Besançon\n'],
  ['windows-1253', 'bcedefece13bd0fcebe70ac3e9fef1e3eff23bc1e8deede10a', 'Όνομα;Πόλη\nΓιώργος;Αθήνα\n'],
  ['windows-1254', '41643bde656869720a4179fe652059fd6c64fd7a3bdd7374616e62756c0a47fc6e65fe3b45736b69fe656869720a', 'Ad;Şehir\nAyşe Yıldız;İstanbul\nGüneş;Eskişehir\n'],
  ['windows-1255', 'f9ed3bf2e9f80ae3e5e320ebe4ef3bfaec20e0e1e9e10a', 'שם;עיר\nדוד כהן;תל אביב\n'],
  ['windows-1256', 'c7e1c7d3e33bc7e1e3cfede4c90ae3cde3cf20dae1ed3bc7e1dec7e5d1c90a', 'الاسم;المدينة\nمحمد علي;القاهرة\n'],
  ['windows-1257', '5661726461733b4d6965737461730ade796472fb6e617320d0696d6b75733bd06961756c6961690a52fb74613b50616e6576ebfe79730a', 'Vardas;Miestas\nŽydrūnas Šimkus;Šiauliai\nRūta;Panevėžys\n'],
  ['windows-1258', '486ff22074ea6e3b5468e06e68207068f4ec0a4e677579eade6e2056e36e20d0fdec633bd0e0204ee3de6e670a5472e2cc6e20546869f22048f4cc6e673b4861d2692050686fcc6e670a', 'Họ tên;Thành phố\nNguyễn Văn Đức;Đà Nẵng\nTrần Thị Hồng;Hải Phòng\n'],
  ['windows-874', 'aad7e8cd3be0c1d7cda70acac1aad2c23ba1c3d8a7e0b7be0a', 'ชื่อ;เมือง\nสมชาย;กรุงเทพ\n'],
  ['ibm866', '94a0aca8aba8ef3b83aee0aea40a88a2a0adaea2a03b8caee1aaa2a00a', 'Фамилия;Город\nИванова;Москва\n'],
  ['koi8-r', 'e6c1cdc9ccc9d13be7cfd2cfc40ae9d7c1cecfd7c13bedcfd3cbd7c10a', 'Фамилия;Город\nИванова;Москва\n'],
  ['koi8-u', 'f0d2a6dad7c9ddc53beda6d3d4cf0ab4d7c7c5ce20b7d6c1cb3bfec5d2cea6c7a6d70a', 'Прізвище;Місто\nЄвген Їжак;Чернігів\n'],
  ['shift_jis', '96bc914f3b93738e730a8e52936391be98593b938c8b9e0a', '名前;都市\n山田太郎;東京\n'],
  ['euc-jp', 'ccbec1b03bc5d4bbd40abbb3c5c4c2c0cfba3bc5ecb5fe0aa5b9a5baa5ad3ba4b5a4a4a4bfa4de0a', '名前;都市\n山田太郎;東京\nスズキ;さいたま\n'],
  ['gb18030', 'd0d5c3fb3bb3c7cad00acdf5d0a1c3f73bb1b1bea90a', '姓名;城市\n王小明;北京\n'],
  ['big5', 'a96da6573babb0a5ab0ab3afa470a9fa3ba578a55f0a', '姓名;城市\n陳小明;台北\n'],
  ['euc-kr', 'c0ccb8a73bb5b5bdc30ab1e8b9cebcf63bbcadbfef0a', '이름;도시\n김민수;서울\n']
])('reads a small %s table', (encoding, hex, text) => {
  expect(decodeLegacyText(Buffer.from(hex, 'hex'))).toEqual({ encoding, text })
})

it('finds the encoding when the text comes late in a long plain log', () => {
  const plain = '2026-12-22 10:00:00 INFO worker started\n'.repeat(10_000)
  const log = Buffer.concat([Buffer.from(plain), Buffer.from('c8e2e0ed3b3130300a', 'hex')])

  expect(decodeLegacyText(log)).toEqual({ encoding: 'windows-1251', text: `${plain}Иван;100\n` })
})

it('leaves UTF-8 with a damaged byte alone, since another encoding would garble the rest', () => {
  const damaged = Buffer.concat([Buffer.from('Коваленко'), Buffer.from([0xff]), Buffer.from(';Київ\n')])

  expect(decodeLegacyText(damaged)).toBeNull()
})
