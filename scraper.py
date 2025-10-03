import os
import json
import datetime
import re
import asyncio
import aiohttp
from tqdm import tqdm
from playwright.async_api import async_playwright
from bs4 import BeautifulSoup
from pdfminer.high_level import extract_text as extract_pdf_text

BASE_URL = "https://nptel.ac.in"
ONE_COURSE = {
    "title": "NOC: Data Analytics with Python, IIT Roorkee",
    "url": "https://nptel.ac.in/courses/106107220"
}
DATA_DIR = os.path.join(os.path.dirname(_file_), "../data")
DOWNLOAD_DIR = os.path.join(os.path.dirname(_file_), "pdf_downloads")

def extract_course_info(html):
    soup = BeautifulSoup(html, "html.parser")
    title = next((t.get_text(strip=True) for t in soup.find_all(["h1","h2"]) if t.get_text(strip=True)), "")
    instructors = [t.get_text(strip=True) for t in soup.find_all(['h2', 'div', 'span', 'strong', 'b'])
                   if ('prof.' in t.get_text().lower()) or ('dr.' in t.get_text().lower())]
    instructors = list(dict.fromkeys(instructors))
    description = ""
    for p in soup.find_all("p"):
        if "about the course" in p.get_text().lower():
            description = p.get_text(strip=True)
            break
    if not description:
        for p in soup.find_all("p"):
            if p.get_text(strip=True):
                description = p.get_text(strip=True)
                break
    return {"title": title, "instructors": instructors, "description": description}

async def fetch_page_html(url, playwright):
    browser = await playwright.chromium.launch(headless=True)
    page = await browser.new_page()
    await page.goto(url)
    await page.wait_for_timeout(1800)
    html = await page.content()
    await browser.close()
    return html

async def download_gdrive_pdf_to_folder(gdrive_url, folder, filename=None):
    m = re.search(r'/file/d/([^/]+)', gdrive_url)
    if not m:
        raise ValueError('No file ID found in Google Drive URL')
    file_id = m.group(1)
    base_url = f"https://drive.google.com/uc?export=download&id={file_id}"
    if not filename:
        filename = f"{file_id}.pdf"
    os.makedirs(folder, exist_ok=True)
    save_path = os.path.join(folder, filename)
    session = aiohttp.ClientSession()
    async with session.get(base_url) as resp:
        ctype = resp.headers.get('Content-Type', '')
        content = await resp.read()
        if ctype.startswith('application/pdf') or ctype.startswith('application/octet-stream'):
            with open(save_path, 'wb') as f:
                f.write(content)
            await session.close()
            return save_path
        # confirm prompt/large files: need to repeat with token
        if 'html' in ctype:
            text = content.decode(errors='ignore')
            match = re.search(r'confirm=([0-9A-Za-z\-_]+)', text)
            if not match:
                await session.close()
                raise Exception('Failed to get Google Drive confirm token')
            confirm = match.group(1)
            cookies = resp.cookies
        else:
            await session.close()
            raise Exception('Failed: Could not download as PDF or HTML')
    confirm_url = f"{base_url}&confirm={confirm}"
    async with session.get(confirm_url, cookies=cookies) as resp2:
        ctype2 = resp2.headers.get('Content-Type', '')
        content2 = await resp2.read()
        if ctype2.startswith('application/pdf') or ctype2.startswith('application/octet-stream'):
            with open(save_path, 'wb') as f:
                f.write(content2)
            await session.close()
            return save_path
        else:
            await session.close()
            raise Exception('Still not a PDF after confirm!')

async def download_pdf_and_extract(gdrive_url, title=""):
    try:
        fname = f"{re.sub(r'[^a-zA-Z0-9_]+', '_', title)[:45]}.pdf" if title else None
        file_path = await download_gdrive_pdf_to_folder(gdrive_url, DOWNLOAD_DIR, fname)
        text = extract_pdf_text(file_path)
        return text[:10000].strip()
    except Exception as e:
        return f"Error extracting transcript: {e}"

async def extract_transcripts(playwright, course_url):
    transcripts = []
    browser = await playwright.chromium.launch(headless=False)
    context = await browser.new_context()
    page = await context.new_page()
    await page.goto(course_url)
    await page.wait_for_timeout(2000)
    try:
        print("  Looking for Downloads tab...")
        downloads_tab = page.locator('text=Downloads')
        await downloads_tab.first.click(timeout=6000)
        await page.wait_for_timeout(1500)
    except Exception:
        print("    Downloads tab click failed. Trying JS click fallback...")
        await page.evaluate("""
            () => {
                let el = Array.from(document.querySelectorAll('*'))
                    .find(e=>e.textContent && e.textContent.trim()==='Downloads' && typeof e.click === 'function');
                if (el) el.click();
            }
        """)
        await page.wait_for_timeout(2000)
    try:
        print("  Expanding the Transcripts panel...")
        transcripts_panel = page.locator('text=/Transcripts/i').first
        if not await transcripts_panel.is_visible():
            raise Exception("No Transcripts panel found")
        await transcripts_panel.click()
        await page.wait_for_timeout(1200)
    except Exception as e:
        print("    Could not click Transcripts panel, skipping this course. Reason:", e)
        await page.screenshot(path="no_transcripts_panel.png")
        await browser.close()
        return transcripts
    try:
        await page.wait_for_selector('.assignments.download-type.selected .d-data.svelte-lho6pt', timeout=15000)
    except Exception:
        print("    Transcripts rows did not load in 15 seconds, skipping course.")
        await page.screenshot(path="no_transcripts_table.png")
        await browser.close()
        return transcripts
    rows = await page.query_selector_all('.assignments.download-type.selected .d-data.svelte-lho6pt')
    print(f"  Found {len(rows)} transcript rows for {course_url}")

    for index, row in enumerate(rows):
        try:
            chapter_title_span = await row.query_selector('span.c-name')
            if not chapter_title_span: continue
            chapter_title = await chapter_title_span.inner_text()
            pseudo_dropdown = await row.query_selector('.c-language .pseudo-input')
            if pseudo_dropdown:
                await pseudo_dropdown.click()
                await page.wait_for_timeout(500)
                parent_div = await pseudo_dropdown.evaluate_handle('el => el.parentElement')
                options_ul = await parent_div.query_selector('ul.pseudo-options')
                if options_ul:
                    options = await options_ul.query_selector_all("li, div")
                    found_option = None
                    for opt in options:
                        txt = (await opt.inner_text()).strip().lower()
                        if "english" in txt and "verified" in txt:
                            found_option = opt
                            break
                    if not found_option:
                        for opt in options:
                            txt = (await opt.inner_text()).strip().lower()
                            if "english" in txt:
                                found_option = opt
                                break
                    if found_option:
                        await found_option.click()
                        await page.wait_for_timeout(800)
            link_a = await row.query_selector('a[download], a[href*="drive.google.com"], a[href$=".pdf"]')
            if not link_a:
                print(f"    Row {index+1}: No transcript PDF link found! Skipping.")
                continue
            file_url = await link_a.get_attribute('href')
            print(f"    Row {index+1}: Downloading transcript for '{chapter_title.strip()}': {file_url[:60]} ...")
            transcript_text = await download_pdf_and_extract(file_url, chapter_title)
            transcripts.append({
                "pdf_title": chapter_title.strip(),
                "pdf_url": file_url,
                "transcript_text": transcript_text.strip(),
            })
            await page.wait_for_timeout(300)
            print(f"    Row {index+1}: Saved transcript.")
        except Exception as e:
            print(f"    Error for transcript row {index+1}: {e}")
    print(f"  Downloaded {len(transcripts)} transcripts for {course_url}")
    await browser.close()
    return transcripts

async def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(DOWNLOAD_DIR, exist_ok=True)
    output_filename = f"courses_details_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    DETAILS_PATH = os.path.join(DATA_DIR, output_filename)
    async with async_playwright() as playwright:
        course = ONE_COURSE
        print(f"For testing: fixed course: {course['url']}")
        html = await fetch_page_html(course["url"], playwright)
        info = extract_course_info(html)
        results = []
        # Only one course for now!
        transcripts = await extract_transcripts(playwright, course["url"])
        results.append({
            "title": info.get("title") or course.get("title", ""),
            "url": course["url"],
            "instructors": info.get("instructors", []),
            "description": info.get("description", ""),
            "transcripts": transcripts,
        })
        if results:
            with open(DETAILS_PATH, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            print(f"Saved details for {len(results)} courses to {DETAILS_PATH}")
        else:
            print("No course data scraped. Please check selectors and site structure.")

if _name_ == "_main_":
    asyncio.run(main())