# Kaggle Stories Generator – כתיבת ספר ארוך על GPU של Kaggle

מערכת שכותבת ספר/סיפור ארוך (בעברית או בכל שפה) על GPU חינמי של Kaggle: תכנון עלילה, כתיבת פרקים עם שמירת המשכיות ועריכה, בהפעלה מ-GitHub Actions, עם קורא Markdown בדף GitHub Pages.

## איך זה עובד

1. מריצים את ה-workflow **Write book on Kaggle** (`.github/workflows/write-book.yml`) עם הפרמטרים:
   - `title` – שם הספר
   - `instructions` – ז'אנר, עלילה, דמויות, טון וכל הנחיה נוספת
   - `language` – שפת הספר (ברירת מחדל: Hebrew)
   - `hours` – זמן ריצה בשעות (מגבלת סשן Kaggle היא כ-12)
   - `chapter_tokens` – מקסימום טוקנים לפרק (ברירת מחדל 4000)
   - `context_tokens` – תקציב ההקשר (ברירת מחדל 12000)
   - `model_id` – מודל מ-Hugging Face (ברירת מחדל `Qwen/Qwen3.8-27B`)
   - `quant` – `bnb4` (כיווץ 4-bit בטעינה) או `none` (מודל שכבר מכווץ)
2. `scripts/build_kernel.py` בונה קרנל Kaggle מתוך `kaggle/main.py` (עם קונפיגורציה מוטמעת כ-base64) ודוחף אותו.
3. בקרנל (`kaggle/main.py`) המודל:
   - כותב הערות סיפור (רעיון, דמויות, עולם, סוף)
   - בונה תוכנית פרקים בהתאם למהירות היצירה ולזמן שהוקצה
   - כותב פרק-פרק, ולאחר כל פרק כותב סיכום קצר להמשכיות
   - שומר את הפלט ב-`/kaggle/working` (`book.md`, קובצי פרקים, הערות, תוכנית)
4. ה-workflow **Fetch book from Kaggle** (`.github/workflows/fetch-book.yml`) מקבל `slug` של הקרנל ומוריד את הפלטים (Artifact בשם `book`).

## אתר הקריאה

`docs/index.html` – קורא Markdown בעברית (RTL) עם עורך טקסט, טעינת קובץ `.md` ועוד, לפריסה ב-GitHub Pages.

## דרישות

- סודות ב-GitHub Actions: `KAGGLE_USERNAME` ו-`KAGGLE_API_TOKEN` (כמו גם `KAGGLE_KEY` בהתאם ל-workflow)
- חשבון Kaggle מאומת טלפונית עם GPU זמין

## מבנה

| נתיב | תפקיד |
|---|---|
| `.github/workflows/write-book.yml` | הפעלת כתיבת הספר בקרנל Kaggle |
| `.github/workflows/fetch-book.yml` | הורדת הספר שהסתיים |
| `kaggle/main.py` | קוד הכתיבה שרץ ב-Kaggle |
| `scripts/build_kernel.py` | בניית קרנל Kaggle והזרקת הקונפיגורציה |
| `docs/index.html` | קורא Markdown בדפדפן |
