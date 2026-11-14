"""Локальный SOCKS5-прокси поверх ключа Outline (Shadowsocks AEAD, chacha20-ietf-poly1305).

Ключ берётся из строки `proxy=ss://...` в .env. Скрипты ходят через socks5h://127.0.0.1:1080.
Запуск (держать открытым, пока идёт сбор):  python3.11 scripts/scraping-sites/ss_local.py [порт]
"""
import os
import sys
import base64
import asyncio
import hashlib
import struct
from urllib.parse import urlsplit, unquote
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives import hashes
from dotenv import dotenv_values

ENV = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '.env')
KEY_LEN = SALT_LEN = 32
TAG_LEN = 16
MAX_CHUNK = 0x3FFF


def ParseKey(url):
    parts = urlsplit(url)
    user = unquote(parts.netloc.rsplit('@', 1)[0])
    if ':' not in user:
        user = base64.urlsafe_b64decode(user + '=' * (-len(user) % 4)).decode()
    method, password = user.split(':', 1)
    if method.lower() != 'chacha20-ietf-poly1305':
        sys.exit(f'Метод {method} не поддерживается')
    host, port = parts.netloc.rsplit('@', 1)[1].rsplit(':', 1)
    return host, int(port), password


def MasterKey(password):
    """EVP_BytesToKey (MD5), как в shadowsocks"""
    key, prev = b'', b''
    while len(key) < KEY_LEN:
        prev = hashlib.md5(prev + password.encode()).digest()
        key += prev
    return key[:KEY_LEN]


def SubKey(master, salt):
    return HKDF(algorithm=hashes.SHA1(), length=KEY_LEN, salt=salt, info=b'ss-subkey').derive(master)


class Cipher:
    def __init__(self, master, salt):
        self.aead = ChaCha20Poly1305(SubKey(master, salt))
        self.counter = 0

    def Nonce(self):
        nonce = self.counter.to_bytes(12, 'little')
        self.counter += 1
        return nonce

    def Encrypt(self, data):
        out = b''
        for i in range(0, len(data), MAX_CHUNK):
            chunk = data[i:i + MAX_CHUNK]
            out += self.aead.encrypt(self.Nonce(), struct.pack('!H', len(chunk)), None)
            out += self.aead.encrypt(self.Nonce(), chunk, None)
        return out

    def Decrypt(self, data):
        return self.aead.decrypt(self.Nonce(), data, None)


async def Pipe(reader, writer, transform):
    try:
        while True:
            data = await reader.read(MAX_CHUNK)
            if not data:
                break
            writer.write(transform(data))
            await writer.drain()
    except Exception:  # noqa: BLE001
        pass
    finally:
        try:
            writer.close()
        except Exception:  # noqa: BLE001
            pass


async def Downstream(remote_reader, client_writer, master):
    try:
        salt = await remote_reader.readexactly(SALT_LEN)
        cipher = Cipher(master, salt)
        while True:
            head = await remote_reader.readexactly(2 + TAG_LEN)
            length = struct.unpack('!H', cipher.Decrypt(head))[0] & MAX_CHUNK
            body = await remote_reader.readexactly(length + TAG_LEN)
            client_writer.write(cipher.Decrypt(body))
            await client_writer.drain()
    except Exception:  # noqa: BLE001  конец соединения или обрыв
        pass
    finally:
        try:
            client_writer.close()
        except Exception:  # noqa: BLE001
            pass


async def Handle(reader, writer, server, master):
    try:
        # SOCKS5: приветствие без авторизации
        header = await reader.readexactly(2)
        await reader.readexactly(header[1])
        writer.write(b'\x05\x00')
        request = await reader.readexactly(4)
        if request[1] != 1:  # только CONNECT
            writer.write(b'\x05\x07\x00\x01' + b'\x00' * 6)
            writer.close()
            return
        atyp = request[3]
        if atyp == 1:
            address = b'\x01' + await reader.readexactly(4)
        elif atyp == 3:
            n = await reader.readexactly(1)
            address = b'\x03' + n + await reader.readexactly(n[0])
        elif atyp == 4:
            address = b'\x04' + await reader.readexactly(16)
        else:
            writer.close()
            return
        address += await reader.readexactly(2)
        remote_reader, remote_writer = await asyncio.wait_for(asyncio.open_connection(*server), 15)
        salt = os.urandom(SALT_LEN)
        cipher = Cipher(master, salt)
        remote_writer.write(salt + cipher.Encrypt(address))
        writer.write(b'\x05\x00\x00\x01' + b'\x00' * 6)
        await writer.drain()
        await asyncio.gather(Pipe(reader, remote_writer, cipher.Encrypt), Downstream(remote_reader, writer, master))
    except Exception:  # noqa: BLE001
        try:
            writer.close()
        except Exception:  # noqa: BLE001
            pass


async def Main(port):
    key = dotenv_values(ENV).get('proxy')
    if not key:
        sys.exit('В .env нет строки proxy=ss://...')
    host, server_port, password = ParseKey(key.strip().strip('"\''))
    master = MasterKey(password)
    server = await asyncio.start_server(lambda r, w: Handle(r, w, (host, server_port), master), '127.0.0.1', port)
    print(f'Outline-прокси: socks5h://127.0.0.1:{port} -> {host}:{server_port}', flush=True)
    async with server:
        await server.serve_forever()


if __name__ == '__main__':
    asyncio.run(Main(int(sys.argv[1]) if len(sys.argv) > 1 else 1080))
