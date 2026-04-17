import argparse
import csv
import json
import os
import re
import time
from dataclasses import asdict, dataclass
from typing import List, Optional
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

BASE_URL = "https://www.kobe-np.co.jp"
LIST_URL = "https://www.kobe-np.co.jp/news/jiken/"
OUTPUT_CSV = "kobe_jiken_top10.csv"
TARGET_ARTICLES = 10
MAX_CANDIDATES = 30
REQUEST_TIMEOUT = 30
SLEEP_SEC = 1.0
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/123.0.0.0 Safari/537.36"
)


@dataclass
class Article:
    title: str
    datetime: str
    risk_score: int
    summary: str
    body: str
    url: str


class KobeJikenScraper:
    def __init__(self) -> None:
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": USER_AGENT,
                "Accept-Language": "ja,en-US;q=0.9,en;q=0.8",
                "Referer": BASE_URL,
            }
        )

    def fetch_html(self, url: str) -> str:
        resp = self.session.get(url, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        resp.encoding = resp.apparent_encoding or resp.encoding
        return resp.text

    def get_candidate_article_urls(self, limit: int = MAX_CANDIDATES) -> List[str]:
        html = self.fetch_html(LIST_URL)
        soup = BeautifulSoup(html, "html.parser")

        links: List[str] = []
        seen = set()

        selectors = [
            "main a[href]",
            "article a[href]",
            "section a[href]",
            "a[href]",
        ]
        for selector in selectors:
            for a in soup.select(selector):
                href = a.get("href")
                text = a.get_text(" ", strip=True)
                abs_url = self._normalize_article_url(href)
                if self._is_article_candidate(abs_url, text) and abs_url not in seen:
                    seen.add(abs_url)
                    links.append(abs_url)
                    if len(links) >= limit:
                        return links

        return links[:limit]

    def scrape_article(self, url: str) -> Article:
        html = self.fetch_html(url)
        soup = BeautifulSoup(html, "html.parser")

        title = self._extract_title(soup)
        published = self._extract_datetime(soup)
        body = self._extract_body(soup)

        if self._looks_truncated(body):
            raise ValueError("本文が省略されているためスキップしました。")

        risk_score, summary = score_and_summarize(title, body)

        return Article(
            title=title,
            datetime=published,
            risk_score=risk_score,
            summary=summary,
            body=body,
            url=url,
        )

    def _normalize_article_url(self, href: Optional[str]) -> Optional[str]:
        if not href:
            return None
        abs_url = urljoin(BASE_URL, href)
        if not abs_url.startswith(BASE_URL):
            return None
        if not abs_url.endswith(".shtml"):
            return None
        return abs_url

    def _is_article_candidate(self, url: Optional[str], text: str) -> bool:
        if not url or not text:
            return False
        if "/news/" not in url:
            return False
        ng_words = {"トップ", "ログイン", "ヘルプ", "会社案内", "記事検索", "過去記事"}
        if text in ng_words:
            return False
        if len(text) < 8:
            return False
        return True

    def _extract_title(self, soup: BeautifulSoup) -> str:
        selectors = [
            "h1",
            "meta[property='og:title']",
            "meta[name='twitter:title']",
            "title",
        ]
        for selector in selectors:
            node = soup.select_one(selector)
            if not node:
                continue
            if node.name == "meta":
                value = (node.get("content") or "").strip()
            else:
                value = node.get_text(" ", strip=True)
            value = re.sub(r"\|.*$", "", value).strip()
            if value:
                return value
        return "タイトル不明"

    def _extract_datetime(self, soup: BeautifulSoup) -> str:
        for script in soup.find_all("script", type="application/ld+json"):
            raw = script.string or script.get_text(strip=True)
            if not raw:
                continue
            try:
                data = json.loads(raw)
            except Exception:
                continue
            values = data if isinstance(data, list) else [data]
            for item in values:
                if isinstance(item, dict):
                    for key in ["datePublished", "dateCreated", "dateModified"]:
                        value = item.get(key)
                        if isinstance(value, str) and value.strip():
                            return value.strip()

        time_tag = soup.find("time")
        if time_tag:
            dt = (time_tag.get("datetime") or time_tag.get_text(" ", strip=True)).strip()
            if dt:
                return dt

        text = soup.get_text("\n", strip=True)
        patterns = [
            r"(20\d{2}/\d{1,2}/\d{1,2}\s+\d{1,2}:\d{2})",
            r"(20\d{2}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2})?(?:[+\-]\d{2}:?\d{2}|Z)?)",
            r"(\d{1,2}/\d{1,2}\s+\d{1,2}:\d{2})",
        ]
        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                return match.group(1)

        return "日時不明"

    def _extract_body(self, soup: BeautifulSoup) -> str:
        for script in soup.find_all("script", type="application/ld+json"):
            raw = script.string or script.get_text(strip=True)
            if not raw:
                continue
            try:
                data = json.loads(raw)
            except Exception:
                continue
            values = data if isinstance(data, list) else [data]
            for item in values:
                if isinstance(item, dict):
                    article_body = item.get("articleBody")
                    if isinstance(article_body, str):
                        cleaned = self._clean_text(article_body)
                        if cleaned and not self._looks_truncated(cleaned):
                            return cleaned

        candidate_selectors = [
            "[itemprop='articleBody']",
            ".article-body",
            ".articleBody",
            ".entry-content",
            ".contents",
            "article",
            "main",
        ]

        for selector in candidate_selectors:
            node = soup.select_one(selector)
            if not node:
                continue
            paragraphs = []
            for p in node.select("p"):
                txt = self._clean_text(p.get_text(" ", strip=True))
                if self._looks_like_body_paragraph(txt):
                    paragraphs.append(txt)
            body = "\n".join(paragraphs).strip()
            if body and not self._looks_truncated(body):
                return body

        lines = [self._clean_text(x) for x in soup.get_text("\n").splitlines()]
        lines = [x for x in lines if self._looks_like_body_paragraph(x)]
        body = "\n".join(lines[:20]).strip()
        if body:
            return body
        return "本文を取得できませんでした。"

    def _clean_text(self, text: str) -> str:
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def _looks_like_body_paragraph(self, text: str) -> bool:
        if not text:
            return False
        ng_patterns = [
            "この記事は会員限定",
            "この記事は 会員限定",
            "残り",
            "全文",
            "続きを読む",
            "印刷",
            "友だち追加",
            "神戸新聞ホーム",
            "事件・事故",
            "地域の事件・事故",
            "きょうの注目記事",
            "サービス・事業",
            "ログイン",
            "申し込む",
            "会員登録",
        ]
        if any(x in text for x in ng_patterns):
            return False
        if len(text) < 20:
            return False
        return True

    def _looks_truncated(self, text: str) -> bool:
        bad_patterns = [
            r"残り\s*\d+\s*文字",
            r"全文\s*\d+\s*文字",
            r"会員限定",
            r"続きを読む",
        ]
        if any(re.search(p, text) for p in bad_patterns):
            return True
        if len(text) < 40:
            return True
        return False


def normalize_digits(text: str) -> str:
    return text.translate(str.maketrans("０１２３４５６７８９", "0123456789"))


def extract_max_count(text: str, patterns: list[str]) -> int:
    text = normalize_digits(text)
    values = []
    for pattern in patterns:
        for m in re.finditer(pattern, text):
            try:
                values.append(int(m.group(1)))
            except Exception:
                pass
    return max(values) if values else 0


def extract_deaths(text: str) -> int:
    patterns = [
        r"(\d+)人が死亡",
        r"(\d+)人死亡",
        r"死亡者は(\d+)人",
        r"死者(\d+)人",
        r"(\d+)人が亡くなった",
    ]
    count = extract_max_count(text, patterns)
    if count == 0 and any(k in text for k in ["死亡", "殺害", "遺体", "亡くなった"]):
        return 1
    return count


def extract_serious_injuries(text: str) -> int:
    patterns = [
        r"(\d+)人が重傷",
        r"(\d+)人重傷",
        r"重傷者は(\d+)人",
        r"重体が(\d+)人",
        r"意識不明が(\d+)人",
    ]
    count = extract_max_count(text, patterns)
    if count == 0 and any(k in text for k in ["重傷", "重体", "意識不明"]):
        return 1
    return count


def extract_minor_injuries(text: str) -> int:
    patterns = [
        r"(\d+)人が軽傷",
        r"(\d+)人軽傷",
        r"軽傷者は(\d+)人",
        r"(\d+)人がけが",
        r"(\d+)人けが",
        r"負傷者は(\d+)人",
    ]
    count = extract_max_count(text, patterns)
    if count == 0 and any(k in text for k in ["軽傷", "けが", "負傷"]):
        return 1
    return count


def extract_transport_count(text: str) -> int:
    patterns = [
        r"(\d+)人が搬送",
        r"(\d+)人搬送",
        r"搬送されたのは(\d+)人",
    ]
    return extract_max_count(text, patterns)


def extract_total_victims(text: str) -> int:
    patterns = [
        r"(\d+)人が死傷",
        r"死傷者は(\d+)人",
        r"(\d+)人が被害",
        r"被害者は(\d+)人",
    ]
    return extract_max_count(text, patterns)


def extract_max_yen(text: str) -> int:
    text = normalize_digits(text)
    amounts = []

    for m in re.finditer(r"(\d+(?:\.\d+)?)億(\d+)?万?円", text):
        oku = float(m.group(1))
        man = float(m.group(2)) if m.group(2) else 0
        amounts.append(int(oku * 100_000_000 + man * 10_000))

    for m in re.finditer(r"(\d+(?:\.\d+)?)万円", text):
        amounts.append(int(float(m.group(1)) * 10_000))

    for m in re.finditer(r"(\d+(?:\.\d+)?)円", text):
        amounts.append(int(float(m.group(1))))

    return max(amounts) if amounts else 0


def classify_incident_type(text: str) -> str:
    if any(k in text for k in ["殺人", "刺殺", "殺害", "死体遺棄", "強盗殺人"]):
        return "violent_fatal"
    if any(k in text for k in ["不同意性交", "性的暴行", "強制性交"]):
        return "sexual_violence"
    if any(k in text for k in ["強盗", "放火", "爆発"]):
        return "major_crime"
    if any(k in text for k in ["火災", "炎上", "不審火"]):
        return "fire"
    if any(k in text for k in ["詐欺", "横領"]):
        return "fraud"
    if any(k in text for k in ["逮捕", "暴行", "脅迫", "傷害", "ストーカー"]):
        return "crime"
    if any(k in text for k in ["事故", "衝突", "追突", "転落", "はねられた"]):
        return "accident"
    return "other"


def classify_location_type(text: str) -> str:
    if any(k in text for k in ["学校", "保育園", "幼稚園", "学童"]):
        return "school"
    if any(k in text for k in ["病院", "診療所", "介護施設"]):
        return "medical"
    if any(k in text for k in ["駅", "電車", "地下鉄", "空港", "バス"]):
        return "transport"
    if any(k in text for k in ["高速", "国道", "県道", "市道", "交差点"]):
        return "road"
    if any(k in text for k in ["市役所", "公共施設", "消防署", "警察署"]):
        return "public"
    return "general"


def heuristic_risk_score(title: str, body: str) -> int:
    text = normalize_digits(f"{title}\n{body}")

    deaths = extract_deaths(text)
    serious = extract_serious_injuries(text)
    minor = extract_minor_injuries(text)
    transported = extract_transport_count(text)
    total_victims = extract_total_victims(text)
    max_yen = extract_max_yen(text)
    incident_type = classify_incident_type(text)
    location_type = classify_location_type(text)

    score = 0

    # 1. 人的被害
    if deaths > 0:
        if deaths == 1:
            score += 40
        elif deaths <= 3:
            score += 55
        elif deaths <= 5:
            score += 70
        else:
            score += 85

    if serious > 0:
        if serious == 1:
            score += 15
        elif serious <= 3:
            score += 25
        elif serious <= 5:
            score += 35
        else:
            score += 45

    if minor > 0:
        if minor == 1:
            score += 5
        elif minor <= 3:
            score += 10
        elif minor <= 5:
            score += 15
        else:
            score += 20

    if transported > 0:
        if transported == 1:
            score += 3
        elif transported <= 3:
            score += 6
        elif transported <= 10:
            score += 12
        else:
            score += 18

    victim_base = max(total_victims, deaths + serious + minor)
    if victim_base >= 20:
        score += 15
    elif victim_base >= 10:
        score += 10
    elif victim_base >= 5:
        score += 6
    elif victim_base >= 2:
        score += 3

    # 2. 事件種別
    incident_scores = {
        "violent_fatal": 30,
        "sexual_violence": 24,
        "major_crime": 20,
        "fire": 16,
        "fraud": 12,
        "crime": 10,
        "accident": 8,
        "other": 0,
    }
    score += incident_scores.get(incident_type, 0)

    # 3. 社会的影響（場所）
    location_scores = {
        "school": 18,
        "medical": 16,
        "transport": 16,
        "road": 10,
        "public": 14,
        "general": 0,
    }
    score += location_scores.get(location_type, 0)

    # 4. 被害金額
    if max_yen >= 100_000_000:
        score += 25
    elif max_yen >= 50_000_000:
        score += 20
    elif max_yen >= 10_000_000:
        score += 15
    elif max_yen >= 1_000_000:
        score += 8
    elif max_yen >= 100_000:
        score += 4

    # 5. 組み合わせ補正
    if deaths > 0 and location_type in {"school", "medical", "transport", "public"}:
        score += 10

    if serious >= 2 and location_type in {"school", "medical", "transport"}:
        score += 8

    if incident_type == "fraud" and max_yen >= 10_000_000:
        score += 10

    if incident_type in {"fire", "major_crime"} and (deaths > 0 or serious > 0 or minor >= 3):
        score += 10

    if victim_base >= 20:
        score += 15
    elif victim_base >= 10:
        score += 10

    # 6. 微調整
    if score <= 0:
        return 1
    return max(1, min(100, round(score)))


def heuristic_summary(title: str, body: str) -> str:
    text = re.sub(r"\s+", " ", body).strip()
    if not text:
        return title
    if len(text) <= 120:
        return text
    cut = text[:120]
    last_punct = max(cut.rfind("。"), cut.rfind("、"), cut.rfind(" "))
    if last_punct >= 60:
        cut = cut[: last_punct + 1]
    return cut.rstrip() + "…"


def score_and_summarize(title: str, body: str) -> tuple[int, str]:
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        try:
            from openai import OpenAI

            client = OpenAI(api_key=api_key)
            prompt = f"""
次の記事を読んで、以下のJSONだけを返してください。

条件:
- risk_score: 1〜100の整数
- 高いほど高リスク
- 被害範囲・被害程度・社会的影響・死傷者数・被害金額を重視
- summary: 日本語で100文字以内

記事タイトル:
{title}

記事本文:
{body[:6000]}

出力形式:
{{"risk_score": 0, "summary": ""}}
""".strip()

            response = client.responses.create(
                model="gpt-5.4-mini",
                input=prompt,
                temperature=0.2,
            )
            text = response.output_text.strip()
            data = json.loads(text)
            score = int(data["risk_score"])
            summary = str(data["summary"]).strip()
            return max(1, min(100, score)), summary
        except Exception as e:
            print(f"[WARN] OpenAI APIでの判定に失敗したため、ヒューリスティックにフォールバックします: {e}")

    return heuristic_risk_score(title, body), heuristic_summary(title, body)


def save_csv(articles: List[Article], output_path: str) -> None:
    fieldnames = ["title", "datetime", "risk_score", "summary", "body", "url"]
    with open(output_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for article in articles:
            writer.writerow(asdict(article))


def parse_args():
    parser = argparse.ArgumentParser(description="神戸新聞NEXTの事件記事を取得してCSV化します。")
    parser.add_argument("--output", default=OUTPUT_CSV, help="出力CSVファイル名")
    parser.add_argument("--sleep", type=float, default=SLEEP_SEC, help="各記事取得間の待機秒数")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scraper = KobeJikenScraper()
    urls = scraper.get_candidate_article_urls()

    if not urls:
        raise RuntimeError("記事URLを取得できませんでした。HTML構造が変わった可能性があります。")

    print(f"[INFO] 候補記事数: {len(urls)}")
    articles: List[Article] = []

    for i, url in enumerate(urls, start=1):
        if len(articles) >= TARGET_ARTICLES:
            break
        try:
            print(f"[INFO] {i}/{len(urls)} 取得中: {url}")
            article = scraper.scrape_article(url)
            articles.append(article)
            time.sleep(args.sleep)
        except Exception as e:
            print(f"[WARN] 記事取得失敗: {url} -> {e}")

    if len(articles) < TARGET_ARTICLES:
        raise RuntimeError(f"全文取得できた記事が {len(articles)} 件しかありませんでした。")

    save_csv(articles[:TARGET_ARTICLES], args.output)
    print(f"[INFO] CSV保存完了: {args.output}")


if __name__ == "__main__":
    main()
