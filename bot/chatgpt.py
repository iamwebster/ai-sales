"""Local Sign in with ChatGPT for the bot's debug mode."""

import asyncio
import base64
import hashlib
import os
import secrets
import socket
import tempfile
import time
import webbrowser
from pathlib import Path
from urllib.parse import urlencode
from uuid import uuid4

import aiohttp
import jwt
from aiohttp import web
from pydantic import BaseModel, ValidationError


API_URL = "https://api.openai.com/v1"
ISSUER = "https://auth.openai.com"
PLAN_SCOPE = "chatgpt.tokens.use.direct"
CALLBACK_PATH = "/auth/callback"
SESSION_PATH = Path(__file__).resolve().parents[1] / ".chatgpt-session.json"


class SessionError(RuntimeError):
    pass


class _SignInRequired(SessionError):
    pass


class _Session(BaseModel):
    host_id: str
    client_id: str = ""
    subject: str = ""
    access_token: str = ""
    refresh_token: str = ""
    scope: str = ""
    expires_at: float = 0


def _save(path: Path, session: _Session) -> None:
    # NamedTemporaryFile starts with mode 0600. Replace the record as a unit
    # because a refresh can rotate the access and refresh tokens together.
    temporary = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=".chatgpt-session.", delete=False,
    )
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            temporary.write(session.model_dump_json())
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


async def _authorize(session: _Session) -> tuple[str, str, str, str, str]:
    verifier = secrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
    state, nonce = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
    callback = asyncio.get_running_loop().create_future()

    async def receive(request: web.Request) -> web.Response:
        if not secrets.compare_digest(request.query.get("state", "").encode(), state.encode()):
            return web.Response(status=400, text="Состояние запроса не совпало.")
        if callback.done():
            return web.Response(status=400, text="Этот запрос уже обработан.")
        callback.set_result(dict(request.query))
        return web.Response(
            text="Ответ получен. Вернитесь в терминал.",
            headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"},
        )

    app = web.Application()
    app.router.add_get(CALLBACK_PATH, receive, allow_head=False)
    runner = web.AppRunner(app, access_log=None)
    with socket.socket() as listener:
        await runner.setup()
        try:
            listener.bind(("127.0.0.1", 0))
            redirect_uri = f"http://127.0.0.1:{listener.getsockname()[1]}{CALLBACK_PATH}"
            await web.SockSite(runner, listener).start()
            params = {
                "client_id": session.client_id or "dynamic_agent_client",
                "ext_agent_host_id": session.host_id,
                "response_type": "code",
                "redirect_uri": redirect_uri,
                "scope": f"openid profile email offline_access resource.invoke {PLAN_SCOPE}",
                "resource": API_URL,
                "state": state,
                "nonce": nonce,
                "code_challenge": challenge,
                "code_challenge_method": "S256",
            }
            if not session.client_id:
                params["agent_name_hint"] = "AI Sales Bot"
            elif PLAN_SCOPE not in session.scope.split():
                params["prompt"] = "consent"
            url = f"{ISSUER}/api/accounts/authorize?{urlencode(params)}"
            print("Войдите в ChatGPT в браузере и разрешите боту использовать ваш план.", flush=True)
            if not await asyncio.to_thread(webbrowser.open, url):
                print(f"Откройте ссылку в браузере на этом компьютере: {url}", flush=True)
            try:
                result = await asyncio.wait_for(callback, timeout=600)
            except TimeoutError:
                raise SessionError("Время ожидания входа в ChatGPT истекло.") from None
        finally:
            await runner.cleanup()

    if result.get("error") or not result.get("code"):
        raise SessionError("Вход в ChatGPT отменён или отклонён.")
    client_id = result.get("client_id") or session.client_id
    if not client_id.startswith("oaiapp_") or (session.client_id and client_id != session.client_id):
        raise SessionError("ChatGPT вернул неожиданный идентификатор приложения.")
    return client_id, result["code"], redirect_uri, verifier, nonce


async def _request_json(url: str, *, form=None, access_token: str = "") -> dict:
    headers = {"Authorization": f"Bearer {access_token}"} if access_token else {}
    method = "POST" if form is not None else "GET"
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15)) as client:
            async with client.request(method, url, data=form, headers=headers, allow_redirects=False) as response:
                if form and form.get("grant_type") == "refresh_token" and response.status in (400, 401):
                    error = await response.json(content_type=None)
                    if isinstance(error, dict) and error.get("error") == "invalid_grant":
                        raise _SignInRequired("Сессия ChatGPT истекла. Войдите заново.")
                if response.status != 200:
                    raise SessionError(f"Запрос к ChatGPT завершился ошибкой HTTP {response.status}.")
                result = await response.json()
                if not isinstance(result, dict):
                    raise SessionError("ChatGPT вернул неожиданный формат ответа.")
                return result
    except (aiohttp.ClientError, TimeoutError, ValueError):
        raise SessionError("Не удалось получить ответ от ChatGPT.") from None


def _verify_identity(id_token: str, client_id: str, nonce: str) -> str:
    try:
        jwks = jwt.PyJWKClient(f"{ISSUER}/.well-known/jwks.json", timeout=5)
        key = jwks.get_signing_key_from_jwt(id_token)
        claims = jwt.decode(
            id_token, key.key, algorithms=["RS256"], issuer=ISSUER, audience=client_id,
            options={"require": ["sub", "exp", "iat", "nonce"]}, leeway=5,
        )
        if (
            not isinstance(claims["nonce"], str)
            or not secrets.compare_digest(claims["nonce"].encode(), nonce.encode())
            or not claims["sub"]
        ):
            raise jwt.InvalidTokenError()
        return claims["sub"]
    except jwt.PyJWTError:
        raise SessionError("Не удалось подтвердить подлинность входа в ChatGPT.") from None


class ChatGPTSession:
    def __init__(self, path: Path = SESSION_PATH):
        self.path = path
        self.model = ""
        self._session: _Session | None = None
        self._lock = asyncio.Lock()

    def _load(self) -> _Session:
        if self._session is None:
            try:
                self._session = _Session.model_validate_json(self.path.read_bytes())
            except FileNotFoundError:
                self._session = _Session(host_id=uuid4().urn)
                _save(self.path, self._session)
            except ValidationError:
                raise SessionError(f"Файл сессии ChatGPT повреждён: {self.path}") from None
        return self._session

    def _store_tokens(self, session: _Session, tokens: dict) -> str:
        scope = tokens.get("scope", session.scope)
        if not isinstance(scope, str) or PLAN_SCOPE not in scope.split():
            raise SessionError("Нужно разрешить приложению использовать план ChatGPT при входе.")
        access_token, refresh_token = tokens.get("access_token"), tokens.get("refresh_token", session.refresh_token)
        expires_in = tokens.get("expires_in")
        if (
            not isinstance(access_token, str) or not access_token
            or not isinstance(refresh_token, str) or not refresh_token
            or not isinstance(expires_in, int) or expires_in <= 0
        ):
            raise SessionError("ChatGPT вернул неполную сессию.")
        updated = session.model_copy(update={
            "access_token": access_token,
            "refresh_token": refresh_token,
            "scope": scope,
            "expires_at": time.time() + expires_in,
        })
        _save(self.path, updated)
        self._session = updated
        return access_token

    async def sign_in(self) -> str:
        async with self._lock:
            session = self._load()
            client_id, code, redirect_uri, verifier, nonce = await _authorize(session)
            if not session.client_id:
                session = session.model_copy(update={"client_id": client_id})
                _save(self.path, session)
                self._session = session
            tokens = await _request_json(f"{ISSUER}/api/accounts/oauth/token", form={
                "grant_type": "authorization_code", "client_id": client_id, "code": code,
                "code_verifier": verifier, "redirect_uri": redirect_uri, "resource": API_URL,
            })
            id_token = tokens.get("id_token")
            if not isinstance(id_token, str) or not id_token:
                raise SessionError("ChatGPT не вернул подтверждение личности.")
            subject = await asyncio.to_thread(_verify_identity, id_token, client_id, nonce)
            if session.subject and subject != session.subject:
                raise SessionError("Выберите аккаунт ChatGPT, использованный при первом входе.")
            return self._store_tokens(
                session.model_copy(update={"subject": subject, "scope": "", "refresh_token": ""}), tokens,
            )

    async def access_token(self) -> str:
        async with self._lock:
            session = self._load()
            if not session.refresh_token or PLAN_SCOPE not in session.scope.split():
                raise _SignInRequired("Войдите в ChatGPT при запуске бота.")
            if session.access_token and time.time() + 60 < session.expires_at:
                return session.access_token
            tokens = await _request_json(f"{ISSUER}/api/accounts/oauth/token", form={
                "grant_type": "refresh_token", "client_id": session.client_id,
                "refresh_token": session.refresh_token, "resource": API_URL,
            })
            return self._store_tokens(session, tokens)

    async def connect(self) -> str:
        try:
            return await self.access_token()
        except _SignInRequired:
            return await self.sign_in()

    async def list_models(self) -> list[str]:
        catalog = await _request_json(f"{API_URL}/models", access_token=await self.connect())
        return [
            model["slug"] for model in catalog.get("models", [])
            if model.get("visibility") == "list" and model.get("slug")
        ]

    async def prepare(self) -> str:
        configured_model = os.environ.get("CHATGPT_MODEL", "").strip()
        if configured_model:
            await self.connect()
            self.model = configured_model
            return self.model

        available = await self.list_models()
        for slug in ("gpt-6.2-sol", "gpt-6-luna", "gpt-6.1-terra"):
            if slug in available:
                self.model = slug
                return self.model
        raise SessionError(
            "Выберите модель в CHATGPT_MODEL. Список доступных моделей: "
            "uv run main.py --chatgpt-models"
        )


local_session = ChatGPTSession()
