"""Opt-in macOS Keychain login backend. Passwords resolve only inside vault fill.

No subprocess, dump, copy, migration, startup secret hydration, or wildcard origin.
"""
from __future__ import annotations
import ctypes as C
import plistlib
import sys
import threading
import time
from urllib.parse import urlsplit
from agent.vault_backends.base import LoginBackend
from agent.vault_store import VaultItemMeta


class KeychainAccessError(RuntimeError):
    pass


class SecurityClient:
    def __init__(self):
        if sys.platform != 'darwin':
            raise KeychainAccessError('macOS Keychain is unavailable')
        self.cf = C.CDLL('/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation')
        self.sec = C.CDLL('/System/Library/Frameworks/Security.framework/Security')
        p = C.c_void_p
        for name, args, ret in [
            ('CFDictionaryCreateMutable', [p, C.c_long, p, p], p),
            ('CFDictionarySetValue', [p,p,p], None),
            ('CFStringCreateWithCString', [p,C.c_char_p,C.c_uint32], p),
            ('CFDataCreate', [p,p,C.c_long], p),
            ('CFRelease', [p], None),
            ('CFPropertyListCreateData', [p,p,C.c_long,C.c_ulong,p], p),
            ('CFDataGetLength', [p], C.c_long),
            ('CFDataGetBytePtr', [p], p),
        ]:
            f=getattr(self.cf,name); f.argtypes=args; f.restype=ret
        self.sec.SecItemCopyMatching.argtypes=[p,C.POINTER(p)]
        self.sec.SecItemCopyMatching.restype=C.c_int32
        # Headless fill must never block on a hidden legacy-Keychain ACL dialog.
        self.sec.SecKeychainSetUserInteractionAllowed.argtypes=[C.c_ubyte]
        self.sec.SecKeychainSetUserInteractionAllowed.restype=C.c_int32
        if self.sec.SecKeychainSetUserInteractionAllowed(False)!=0:
            raise KeychainAccessError('Unable to disable Keychain interaction')

    def const(self,name):
        lib=self.cf if name.startswith('kCF') else self.sec
        return C.c_void_p.in_dll(lib,name).value

    def query(self, service=None, *, persistent_ref=None):
        cf=self.cf; result=C.c_void_p(); owned=[]
        keys=(C.c_void_p*6).in_dll(cf,'kCFTypeDictionaryKeyCallBacks')
        vals=(C.c_void_p*5).in_dll(cf,'kCFTypeDictionaryValueCallBacks')
        q=cf.CFDictionaryCreateMutable(None,0,C.byref(keys),C.byref(vals))
        if not q: raise KeychainAccessError('Keychain allocation failed')
        data=persistent_ref is not None
        pairs=[('kSecUseAuthenticationUI',self.const('kSecUseAuthenticationUIFail'))]
        try:
            if data:
                buf=C.create_string_buffer(persistent_ref)
                ref=cf.CFDataCreate(None,C.cast(buf,C.c_void_p),len(persistent_ref))
                if not ref: raise KeychainAccessError('Keychain allocation failed')
                owned.append(ref)
                pairs += [('kSecValuePersistentRef',ref),('kSecReturnData',self.const('kCFBooleanTrue')),('kSecMatchLimit',self.const('kSecMatchLimitOne'))]
            else:
                if not isinstance(service,str): raise KeychainAccessError('Keychain service missing')
                s=cf.CFStringCreateWithCString(None,service.encode('utf-8'),0x08000100)
                if not s: raise KeychainAccessError('Keychain allocation failed')
                owned.append(s)
                pairs += [('kSecClass',self.const('kSecClassGenericPassword')),('kSecAttrService',s),('kSecReturnAttributes',self.const('kCFBooleanTrue')),('kSecReturnPersistentRef',self.const('kCFBooleanTrue')),('kSecReturnData',self.const('kCFBooleanFalse')),('kSecMatchLimit',self.const('kSecMatchLimitAll'))]
            for k,v in pairs: cf.CFDictionarySetValue(q,self.const(k),v)
            status=self.sec.SecItemCopyMatching(q,C.byref(result))
            if status == -25300: return None if data else []
            if status != 0: raise KeychainAccessError(f'Keychain access refused; OSStatus {status}')
            if not result.value: raise KeychainAccessError('Keychain result unavailable')
            if data:
                n=cf.CFDataGetLength(result)
                if n<=0 or n>65536: raise KeychainAccessError('Invalid Keychain credential length')
                secret_buf=C.create_string_buffer(n)
                try:
                    C.memmove(secret_buf,cf.CFDataGetBytePtr(result),n)
                    return secret_buf.raw.decode('utf-8')
                except UnicodeDecodeError:
                    raise KeychainAccessError('Keychain credential decoding failed') from None
                finally: C.memset(secret_buf,0,n)
            serialized=cf.CFPropertyListCreateData(None,result,200,0,None)
            if not serialized: raise KeychainAccessError('Keychain metadata unavailable')
            try:
                rows=plistlib.loads(C.string_at(cf.CFDataGetBytePtr(serialized),cf.CFDataGetLength(serialized)))
            finally: cf.CFRelease(serialized)
            return rows if isinstance(rows,list) else [rows]
        except KeychainAccessError: raise
        except (OSError, ValueError, TypeError, C.ArgumentError):
            raise KeychainAccessError('Keychain operation failed') from None
        finally:
            if result.value: cf.CFRelease(result)
            for obj in owned: cf.CFRelease(obj)
            cf.CFRelease(q)


_access_lock=threading.Lock()
_last_access={}

class KeychainLoginBackend(LoginBackend):
    name='keychain'
    display_name='macOS Keychain Access'
    prefix='kc:'

    def __init__(self, cfg, client=None):
        self.items={}
        for item in cfg.get('items', []):
            if not isinstance(item,dict): raise KeychainAccessError('Invalid Keychain mapping')
            service=item.get('service'); origin=item.get('origin')
            if not isinstance(service,str) or not service or not isinstance(origin,str):
                raise KeychainAccessError('Explicit service and origin are required')
            try:
                url=urlsplit(origin)
                valid=url.scheme=='https' and url.hostname and '*' not in url.hostname and not url.username and not url.password and url.path in ('','/') and not url.query and not url.fragment and url.port in (None,443)
            except ValueError: valid=False
            if not valid: raise KeychainAccessError('Exact HTTPS origin is required')
            canonical='https://'+str(urlsplit(origin).hostname)
            if origin.rstrip('/') != canonical:
                raise KeychainAccessError('Use canonical HTTPS origin')
            if service in self.items: raise KeychainAccessError('Duplicate Keychain mapping')
            self.items[service]=canonical
        self.client=client

    def _client(self):
        if self.client is None: self.client=SecurityClient()
        return self.client

    def get_meta(self,handle):
        if not self.owns(handle): return None
        service=handle[len(self.prefix):]
        if service not in self.items: return None
        rows=self._client().query(service)
        if not rows: return None
        if len(rows)!=1 or not isinstance(rows[0],dict):
            raise KeychainAccessError('Keychain match is ambiguous')
        row=rows[0]
        if row.get('svce')!=service: raise KeychainAccessError('Keychain service mismatch')
        identifier=row.get('acct')
        if not isinstance(identifier,str) or not identifier:
            raise KeychainAccessError('Keychain login account is missing')
        return VaultItemMeta(id=handle,kind='login',label=service,origin=self.items[service],created_at='',identifier=identifier,identifier_type='email' if '@' in identifier else 'username')

    def list_items(self):
        return [meta for s in self.items if (meta:=self.get_meta(self.prefix+s)) is not None]

    def resolve_password(self,handle):
        raise KeychainAccessError('Use origin-bound vault fill only')

    def resolve_for_origin(self,handle,page_origin):
        service=handle[len(self.prefix):] if self.owns(handle) else ''
        if self.items.get(service)!=page_origin:
            raise KeychainAccessError('Keychain fill origin mismatch')
        meta=self.get_meta(handle)
        if meta is None: raise KeychainAccessError('Unknown Keychain handle')
        with _access_lock:
            now=time.monotonic()
            if now-_last_access.get(handle,-100)<10:
                raise KeychainAccessError('Keychain fill rate limited; wait before retrying')
            _last_access[handle]=now
        rows=self._client().query(handle[len(self.prefix):])
        if len(rows)!=1 or not isinstance(rows[0].get('v_PersistentRef'),bytes):
            raise KeychainAccessError('Keychain item identity unavailable')
        if rows[0].get('acct')!=meta.identifier:
            raise KeychainAccessError('Keychain account changed')
        password=self._client().query(persistent_ref=rows[0]['v_PersistentRef'])
        if not isinstance(password,str) or not password:
            raise KeychainAccessError('Keychain credential unavailable')
        return password
