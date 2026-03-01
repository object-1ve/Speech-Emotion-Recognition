"""
CTFHub 自动签到脚本

使用方式:
  方式一 (Token模式 - 推荐):
    1. 浏览器登录 CTFHub -> F12 -> Application -> Local Storage
    2. 找到 pro__Access-Token，复制其中的 value 值 (如: ctfhub_sessid=xxxx)
    3. 运行: python ctfhub_checkin.py --token "ctfhub_sessid=xxxx"

  方式二 (账号密码模式 - 需要安装 ddddocr):
    1. pip install ddddocr
    2. 运行: python ctfhub_checkin.py --username "your_account" --password "your_password"

  环境变量方式 (适合定时任务/CI):
    设置 CTFHUB_TOKEN 或 CTFHUB_USERNAME + CTFHUB_PASSWORD

依赖: pip install requests
可选依赖: pip install ddddocr (账号密码登录时自动识别验证码)
"""

import argparse
import base64
import hashlib
import json
import os
import sys
import time

import requests


API_BASE = "https://api.ctfhub.com/User_API"
HEADERS = {"Content-Type": "application/json;charset=UTF-8"}
MAX_CAPTCHA_RETRY = 5


def create_base_session() -> requests.Session:
    """创建基础会话，自动处理代理问题"""
    session = requests.Session()
    session.headers.update(HEADERS)
    # 清除代理，避免代理导致的 SSL 错误
    session.trust_env = False
    return session


def get_session_with_token(token: str) -> requests.Session:
    """使用已有的 token 创建会话"""
    session = create_base_session()
    session.headers["Authorization"] = token
    return session


def get_captcha(session: requests.Session) -> tuple:
    """获取验证码图片，返回 (base64_str, raw_bytes)"""
    resp = session.post(f"{API_BASE}/User/getCaptcha")
    data = resp.json()
    captcha_b64 = data["data"]["captcha"]
    # 去掉 data:image/png;base64, 前缀
    if "," in captcha_b64:
        captcha_b64 = captcha_b64.split(",", 1)[1]
    raw_bytes = base64.b64decode(captcha_b64)
    return captcha_b64, raw_bytes


def recognize_captcha(image_bytes: bytes) -> str:
    """使用 ddddocr 识别验证码"""
    try:
        import ddddocr
    except ImportError:
        print("[!] 需要安装 ddddocr: pip install ddddocr")
        sys.exit(1)

    ocr = ddddocr.DdddOcr(show_ad=False)
    result = ocr.classification(image_bytes)
    return result


def login(username: str, password: str) -> str:
    """登录并返回 token"""
    session = create_base_session()

    # 先获取 cookie
    session.post(f"{API_BASE}/Other/getCookie")

    # 密码 MD5
    password_md5 = hashlib.md5(password.encode()).hexdigest()

    for attempt in range(1, MAX_CAPTCHA_RETRY + 1):
        print(f"[*] 登录尝试 {attempt}/{MAX_CAPTCHA_RETRY} ...")

        # 获取并识别验证码
        _, captcha_bytes = get_captcha(session)
        captcha_text = recognize_captcha(captcha_bytes)
        print(f"[*] 识别验证码: {captcha_text}")

        # 登录请求
        login_data = {
            "account": username,
            "password": password_md5,
            "imgCaptcha": captcha_text,
        }
        resp = session.post(f"{API_BASE}/User/Login", json=login_data)
        result = resp.json()

        if result.get("status"):
            token = result.get("data", {}).get("token", "")
            if not token:
                # 从 cookie 中获取
                for cookie in session.cookies:
                    if cookie.name == "ctfhub_sessid":
                        token = f"ctfhub_sessid={cookie.value}"
                        break
            if not token:
                # 尝试从响应头获取
                token = resp.headers.get("Authorization", "")
            print(f"[+] 登录成功! 用户: {result['data'].get('nickname', username)}")
            return token
        else:
            msg = result.get("msg", "未知错误")
            print(f"[-] 登录失败: {msg}")
            if "验证码" in msg:
                continue
            else:
                print("[!] 非验证码错误，停止重试")
                sys.exit(1)

    print("[!] 验证码识别多次失败，请检查 ddddocr 或手动登录获取 token")
    sys.exit(1)


def check_in(session: requests.Session) -> dict:
    """执行签到"""
    resp = session.post(f"{API_BASE}/User/checkIn", json={})
    return resp.json()


def get_user_info(session: requests.Session) -> dict:
    """获取用户信息"""
    resp = session.post(f"{API_BASE}/User/getUserinfo", json={"target": "self"})
    return resp.json()


def main():
    parser = argparse.ArgumentParser(description="CTFHub 自动签到脚本")
    parser.add_argument("--token", type=str, help="CTFHub session token (如: ctfhub_sessid=xxxx)")
    parser.add_argument("--username", type=str, help="CTFHub 账号")
    parser.add_argument("--password", type=str, help="CTFHub 密码")
    args = parser.parse_args()

    # 优先使用命令行参数，其次环境变量
    token = args.token or os.environ.get("CTFHUB_TOKEN", "")
    username = args.username or os.environ.get("CTFHUB_USERNAME", "")
    password = args.password or os.environ.get("CTFHUB_PASSWORD", "")

    if not token and not (username and password):
        print("请提供登录凭证:")
        print("  --token 'ctfhub_sessid=xxxx'")
        print("  或 --username 'xxx' --password 'xxx'")
        print("  或设置环境变量 CTFHUB_TOKEN / CTFHUB_USERNAME + CTFHUB_PASSWORD")
        sys.exit(1)

    # 登录获取 token
    if not token:
        print("[*] 使用账号密码登录...")
        token = login(username, password)

    # 创建会话
    session = get_session_with_token(token)

    # 获取用户信息
    print("[*] 获取用户信息...")
    user_resp = get_user_info(session)
    if user_resp.get("status"):
        info = user_resp.get("data", {})
        print(f"[+] 当前用户: {info.get('nickname', 'N/A')}")
        print(f"    金币: {info.get('coin', 'N/A')}  经验: {info.get('exp', 'N/A')}")
    else:
        print(f"[-] 获取用户信息失败: {user_resp.get('msg', '未知错误')}")
        print("[!] Token 可能已过期，请重新获取")
        sys.exit(1)

    # 签到
    print("[*] 正在签到...")
    result = check_in(session)

    if result.get("status"):
        print(f"[+] 签到成功! {result.get('msg', '')}")
        reward = result.get("data", {})
        if reward:
            print(f"    奖励: {json.dumps(reward, ensure_ascii=False)}")
    else:
        msg = result.get("msg", "未知错误")
        print(f"[-] 签到结果: {msg}")
        if "已签到" in msg or "already" in msg.lower():
            print("[*] 今天已经签到过了")

    # 再次获取用户信息查看最新状态
    user_resp = get_user_info(session)
    if user_resp.get("status"):
        info = user_resp.get("data", {})
        print(f"[*] 签到后 - 金币: {info.get('coin', 'N/A')}  经验: {info.get('exp', 'N/A')}")

    print("[*] 完成!")


if __name__ == "__main__":
    main()
