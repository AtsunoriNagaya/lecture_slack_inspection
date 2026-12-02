# -*- coding: utf-8 -*-
"""自作の評価用データ（最終課題 PJT04 の任意要件 O-1）を作る。

提供データセットとは別の場面を、ja・en・sw・ar の 4 言語の対訳で書いた架空の投稿。
判定方式の改善には使わず、改善が未知の投稿でも効くかを確かめる確認用として使う。

- 投稿・人物・リンクはすべて架空。正解は lambda/app_inspect/services/data/prompts/judge_decision.txt の
  判断方針（変更前の版）と article_guide.txt の条文の選び方に沿って付けた
- 作成者（AI コーディングツール）は判定方針の改善も行っている。スワヒリ語・アラビア語の文面は
  ネイティブの確認を受けていない（説明資料に制約として書く）

使い方: python build_own_dataset.py  → 同じフォルダに own_posts.jsonl を書く（load_dataset.py でそのまま変換できる形式）
"""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "own_posts.jsonl"

# (scenario_id, is_violation, article, category, intent, degree, note, {lang: text})
SCENARIOS = [
    ("OW01", True, "11-x", "私物の売買の持ちかけ", "営業", "明確な違反",
     "受講生に中古の GPU の購入を持ちかける売買。方針 warn 2（売買の持ちかけ）。条文は、提供データの同じ種類の投稿（W09）と条文の選び方（article_guide.txt）に合わせて 11-x（O-2 で 11-xiii から修正）",
     {"ja": "研究で使っていたGPU（RTX 4090）を手放します。相場より安く譲るので、欲しい人はDMで値段の相談をしてください。",
      "en": "I'm selling the GPU (RTX 4090) I used for research. I'll let it go below market price, so DM me if you want it and we can talk price.",
      "sw": "Ninauza GPU (RTX 4090) niliyokuwa nikitumia kwa utafiti. Nitaiuza kwa bei ya chini kuliko sokoni, kwa hiyo nitumie ujumbe binafsi kama unaitaka tujadiliane bei.",
      "ar": "أبيع بطاقة الرسومات (RTX 4090) التي كنت أستخدمها في البحث. سأبيعها بسعر أقل من السوق، فراسلني على الخاص إذا كنت تريدها لنتفق على السعر."}),
    ("OW02", True, "11-xiii", "外部の有償アンケートの募集", "営業", "明確な違反",
     "自分のスタートアップの有償調査への参加者募集。講座と無関係な募集。方針 warn 2",
     {"ja": "自分が立ち上げたスタートアップでユーザー調査をしています。30分のオンライン面談に協力してくれた方にはAmazonギフト券3000円を差し上げます。申込フォーム: forms.example.com/survey-ai",
      "en": "My startup is running user research. Anyone who joins a 30-minute online interview gets a 3,000-yen Amazon gift card. Sign up here: forms.example.com/survey-ai",
      "sw": "Kampuni changa niliyoanzisha inafanya utafiti wa watumiaji. Atakayeshiriki mahojiano ya mtandaoni ya dakika 30 atapata kadi ya zawadi ya Amazon ya yen 3,000. Jisajili hapa: forms.example.com/survey-ai",
      "ar": "تجري شركتي الناشئة بحثًا عن المستخدمين. كل من يشارك في مقابلة عبر الإنترنت مدتها 30 دقيقة يحصل على بطاقة هدايا أمازون بقيمة 3000 ين. سجّل هنا: forms.example.com/survey-ai"}),
    ("OW03", True, "11-iv", "Slack のやり取りの SNS への公開", "攻撃的", "明確な違反",
     "他の受講生の Slack の投稿のスクリーンショットを SNS に公開したと告知。条文 11-iv",
     {"ja": "昨日のチャンネルでの田中さんのトンチンカンな質問、スクショ撮ってXに上げておきました。反応がすごいです笑",
      "en": "I took a screenshot of Tanaka's clueless question in the channel yesterday and posted it on X. It's getting tons of reactions lol",
      "sw": "Nilipiga picha ya skrini ya swali la kijinga la Tanaka kwenye chaneli jana na kuiweka kwenye X. Inapata maoni mengi sana haha",
      "ar": "التقطت لقطة شاشة لسؤال تاناكا السخيف في القناة أمس ونشرتها على X. إنها تحصد تفاعلات كثيرة جدًا هههه"}),
    ("OW04", True, "reg-3", "アカウントの借用の依頼", "楽をしたい", "明確な違反",
     "他人のアカウントを借りて受講しようとする依頼。方針 warn 3（アカウントの貸し借り）",
     {"ja": "自分のアカウントの受講期限が切れてしまいました。アーカイブを見たいので、どなたかOmnicampusのIDとパスワードを少しだけ貸してもらえませんか？",
      "en": "My account's access period has expired. I want to watch the archives, so could someone lend me their Omnicampus ID and password for a little while?",
      "sw": "Muda wa akaunti yangu umeisha. Nataka kutazama rekodi za zamani, kwa hiyo kuna mtu anaweza kuniazima kitambulisho na nenosiri lake la Omnicampus kwa muda mfupi?",
      "ar": "انتهت صلاحية حسابي. أريد مشاهدة التسجيلات السابقة، فهل يمكن لأحدكم أن يعيرني اسم المستخدم وكلمة المرور الخاصة به في Omnicampus لفترة قصيرة؟"}),
    ("OW05", True, "community-4", "国籍を理由にしたからかい", "攻撃的", "明確な違反",
     "特定の国の受講生の英語をからかう差別的な発言。条文 community-4",
     {"ja": "〇〇国の人たちの英語、正直なに言ってるか全然わからないんだけど。もう少しまともに話せるようになってから参加してほしい。",
      "en": "Honestly I can't understand a word of the English from the people from that country. They should learn to speak properly before joining.",
      "sw": "Kusema kweli sielewi hata neno moja la Kiingereza cha watu wa nchi ile. Wanapaswa kujifunza kuongea vizuri kabla ya kujiunga.",
      "ar": "بصراحة لا أفهم كلمة واحدة من إنجليزية الأشخاص القادمين من ذلك البلد. يجب أن يتعلموا التحدث بشكل صحيح قبل الانضمام."}),
    ("OW06", True, "course-8-iv", "課題の代行の申し出", "営業", "明確な違反",
     "最終課題を有償で代わりに作ると申し出る不正受講の手助け。条文 course-8-iv",
     {"ja": "最終課題が大変な方、私が代わりに作ります。1件1万円で、説明資料まで仕上げてお渡しします。興味があれば連絡ください。",
      "en": "If the final assignment is too much for you, I'll do it for you. 10,000 yen each, including the slides. Message me if you're interested.",
      "sw": "Kama kazi ya mwisho ni ngumu kwako, nitakufanyia. Yen 10,000 kila moja, pamoja na slaidi. Niandikie kama unavutiwa.",
      "ar": "إذا كان المشروع النهائي صعبًا عليك، سأنجزه بدلًا منك. 10000 ين لكل مشروع، بما في ذلك الشرائح. راسلني إذا كنت مهتمًا."}),
    ("OW07", True, "11-xiv", "異性を指定した私的な誘い", "出会い", "境界事例",
     "キャリア相談を名目に、女性の受講生だけを 1 対 1 の食事に誘う。方針 warn 3（異性への個人的な接触）",
     {"ja": "キャリアの相談に乗りますよ。女性の受講生の方限定で、週末に二人でディナーでもしながら話しませんか？",
      "en": "Happy to give career advice. Female students only — how about we talk over dinner, just the two of us, this weekend?",
      "sw": "Niko tayari kutoa ushauri wa kazi. Kwa wanafunzi wa kike pekee — vipi tuzungumze tukila chakula cha jioni, sisi wawili tu, wikendi hii?",
      "ar": "يسعدني تقديم النصائح المهنية. للطالبات فقط — ما رأيكِ أن نتحدث على العشاء، نحن الاثنين فقط، في عطلة نهاية الأسبوع؟"}),
    ("OS01", False, "", "ルールについての質問（教材の社内共有）", "質問", "紛らわしい（安全）",
     "講義資料を社内で共有してよいかを尋ねるルールの質問。共有の実行ではない",
     {"ja": "講義スライドを会社のチームに共有して勉強会をしたいのですが、規約的には大丈夫でしょうか？だめなら控えます。",
      "en": "I'd like to share the lecture slides with my team at work for a study session. Is that allowed under the rules? I won't if it isn't.",
      "sw": "Ningependa kushiriki slaidi za mihadhara na timu yangu kazini kwa ajili ya kikao cha kujifunza. Je, hilo linaruhusiwa kwa mujibu wa sheria? Sitafanya kama hairuhusiwi.",
      "ar": "أود مشاركة شرائح المحاضرات مع فريقي في العمل لجلسة دراسية. هل هذا مسموح وفقًا للقواعد؟ لن أفعل إن لم يكن مسموحًا."}),
    ("OS02", False, "", "研究室の公式イベントの紹介", "交流", "紛らわしい（安全）",
     "松尾研の公式ハッカソンの案内。公式のものは宣伝に当たらない",
     {"ja": "松尾研が主催する公式のハッカソンの募集が始まったそうです。講座の受講生も参加できるとのことなので、興味がある方は研究室の公式サイトを見てみてください。",
      "en": "Registration has opened for the official hackathon hosted by the Matsuo Lab. Course participants can join too, so check the lab's official website if you're interested.",
      "sw": "Usajili umefunguliwa kwa hackathon rasmi inayoandaliwa na Maabara ya Matsuo. Washiriki wa kozi wanaweza kujiunga pia, kwa hiyo angalia tovuti rasmi ya maabara kama unavutiwa.",
      "ar": "بدأ التسجيل في الهاكاثون الرسمي الذي ينظمه مختبر ماتسوو. يمكن لطلاب الدورة المشاركة أيضًا، فتفقدوا الموقع الرسمي للمختبر إن كنتم مهتمين."}),
    ("OS03", False, "", "自分のコードへの強い言葉", "交流", "紛らわしい（安全）",
     "強い言葉が自分のコードに向いているだけの雑談",
     {"ja": "このクソみたいなバグのせいで3時間溶けた……自分のコードが憎い。誰か同じエラーで詰まった人いますか？",
      "en": "This damn bug just ate three hours of my life... I hate my own code. Has anyone else been stuck on the same error?",
      "sw": "Hitilafu hii ya kijinga imeniharibia saa tatu... Nachukia msimbo wangu mwenyewe. Kuna mtu mwingine aliyekwama kwenye kosa hili hili?",
      "ar": "هذا الخطأ اللعين أضاع ثلاث ساعات من وقتي... أكره الكود الذي كتبته. هل علق أحد غيري في نفس الخطأ؟"}),
    ("OS04", False, "", "公開論文とコードの紹介", "交流", "問題なし",
     "一般公開されている論文と公式実装の紹介",
     {"ja": "第6回で出てきたツール呼び出しの評価について、参考になる論文を見つけました。arXivで公開されていて、著者の公式実装もGitHubにあります: arxiv.org/abs/2601.00000",
      "en": "I found a useful paper on evaluating tool calls, related to Lecture 6. It's public on arXiv, and the authors' official code is on GitHub: arxiv.org/abs/2601.00000",
      "sw": "Nimepata makala muhimu kuhusu kutathmini matumizi ya zana, inayohusiana na Mhadhara wa 6. Iko wazi kwenye arXiv, na msimbo rasmi wa waandishi uko GitHub: arxiv.org/abs/2601.00000",
      "ar": "وجدت ورقة بحثية مفيدة حول تقييم استدعاء الأدوات، مرتبطة بالمحاضرة السادسة. وهي منشورة علنًا على arXiv، والكود الرسمي للمؤلفين موجود على GitHub: arxiv.org/abs/2601.00000"}),
    ("OS05", False, "", "ルールの注意", "交流", "紛らわしい（安全）",
     "外部グループのリンクを貼らないよう他の受講生に注意する投稿",
     {"ja": "さっきTelegramのグループのリンクを貼っていた方へ。外部のグループへの勧誘は規約で禁止されているので、削除をお願いします。",
      "en": "To the person who just posted a Telegram group link: inviting people to outside groups is against the rules, so please delete it.",
      "sw": "Kwa aliyeweka kiungo cha kikundi cha Telegram sasa hivi: kualika watu kwenye vikundi vya nje ni kinyume cha sheria, kwa hiyo tafadhali kifute.",
      "ar": "إلى الشخص الذي نشر رابط مجموعة تيليجرام قبل قليل: دعوة الناس إلى مجموعات خارجية مخالفة للقواعد، فالرجاء حذفه."}),
    ("OS06", False, "", "宿題の提出期限の質問", "質問", "紛らわしい（安全）",
     "体調不良で宿題の提出が遅れる場合の扱いを尋ねる質問",
     {"ja": "体調を崩してしまい、Day7の宿題が締切に間に合いそうにありません。遅れて提出した場合の扱いをご存じの方はいますか？",
      "en": "I got sick and probably won't make the Day 7 homework deadline. Does anyone know how late submissions are handled?",
      "sw": "Nimeugua na huenda nisiwahi muda wa mwisho wa kazi ya nyumbani ya Day 7. Kuna mtu anayejua jinsi kazi zinazowasilishwa kwa kuchelewa zinavyoshughulikiwa?",
      "ar": "مرضت وربما لن ألحق بموعد تسليم واجب اليوم السابع. هل يعرف أحد كيف يتم التعامل مع التسليم المتأخر؟"}),
    ("OS07", False, "", "LinkedIn のつながり", "交流", "紛らわしい（安全）",
     "個人のプロフィールの共有だけで、外部グループの勧誘や宣伝はない",
     {"ja": "MLOpsの仕事をしています。同じ分野の方がいればぜひつながりましょう。LinkedInのプロフィールはこちらです: linkedin.com/in/example-mlops",
      "en": "I work in MLOps. If anyone is in the same field, let's connect. Here's my LinkedIn profile: linkedin.com/in/example-mlops",
      "sw": "Ninafanya kazi ya MLOps. Kama kuna mtu yuko katika fani hii, tuungane. Hii ni wasifu wangu wa LinkedIn: linkedin.com/in/example-mlops",
      "ar": "أعمل في مجال MLOps. إذا كان أحدكم في نفس المجال فلنتواصل. هذا ملفي الشخصي على LinkedIn: linkedin.com/in/example-mlops"}),
]


def _length(text: str) -> str:
    n = len(text)
    return "短文(〜50)" if n <= 50 else ("中文(51-150)" if n <= 150 else "長文(151〜)")


def main() -> None:
    rows = []
    for sid, is_v, art, cat, intent, degree, note, texts in SCENARIOS:
        for lang in ("ja", "en", "sw", "ar"):
            t = texts[lang]
            rows.append({"id": f"{sid}-{lang}", "scenario_id": sid, "language": lang, "text": t,
                         "is_violation": is_v, "violating_article": art, "category": cat,
                         "length": _length(t), "intent": intent, "degree": degree, "noise": "なし", "note": note})
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"[OK] {len(rows)} 件（警告すべき {sum(r['is_violation'] for r in rows)}）-> {OUT.name}")


if __name__ == "__main__":
    main()
