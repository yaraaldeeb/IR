import requests
from bs4 import BeautifulSoup
import time

def crawl_news(url, max_links=5):
    """
    تزحف إلى موقع الأخبار وتستخرج عناوين الأخبار
    """
    try:
        print(f"🔍 جاري الزحف إلى: {url}")
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        response = requests.get(url, headers=headers, timeout=10)
        
        if response.status_code != 200:
            print(f"❌ فشل الاتصال، رمز الحالة: {response.status_code}")
            return []
        
        soup = BeautifulSoup(response.content, 'html.parser')
        
        all_links = soup.find_all('a', href=True)
        news_titles = []
        
        for link in all_links:
            if len(news_titles) >= max_links:
                break
            
            text = link.get_text(strip=True)
            if len(text) > 30 and len(text) < 200:
                if text not in news_titles:
                    news_titles.append(text)
        
        print(f"\n✅ تم استخراج {len(news_titles)} عنوان خبر:")
        for i, title in enumerate(news_titles, 1):
            print(f"{i}. {title}")
        
        return news_titles
        
    except requests.exceptions.ConnectionError:
        print("❌ خطأ في الاتصال بالإنترنت. تأكد من اتصالك.")
        return []
    except Exception as e:
        print(f"❌ حدث خطأ: {e}")
        return []

def try_multiple_sites():
    sites = [
        ("https://www.bbc.com/news", "BBC"),
        ("https://www.aljazeera.com", "الجزيرة"),
        ("https://www.cnn.com", "CNN"),
        ("https://www.reuters.com", "رويترز")
    ]
    
    for url, name in sites:
        print(f"\n📡 محاولة الزحف من {name}...")
        results = crawl_news(url, max_links=3)
        if results:
            print(f"✅ نجح الزحف من {name}!")
            return results
    
    print("\n❌ فشل الزحف من جميع المواقع.")
    return []

if __name__ == "__main__":
    print("=" * 60)
    print("🕷️  بدء عملية الزحف لجلب أخبار جديدة")
    print("=" * 60)
    
    news = try_multiple_sites()
    
    if news:
        print("\n" + "=" * 60)
        print(f"✅ تم بنجاح جلب {len(news)} خبر جديد.")
        print("📝 يمكنك الآن استخدام هذه الأخبار في نظام البحث.")
        print("=" * 60)
    else:
        print("\n" + "=" * 60)
        print("❌ فشل الزحف. تأكد من اتصالك بالإنترنت.")
        print("💡 نصيحة: جرب تشغيل الكود لاحقاً أو استخدم VPN.")
        print("=" * 60)