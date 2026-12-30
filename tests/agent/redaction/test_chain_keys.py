"""API keys in blockchain RPC URLs and wallet keys under ``*_PK`` names."""

import pytest

from agent.redact import redact_sensitive_text, redact_terminal_output

HEX = "3f9c2a7b1e4d8f0a6c5b9e2d7a1f4c8b"
MIXED = "aB3-xY9_kLmN0pQrStUvWxYz12345678"
UUID = "1fdca607-b33b-43e8-b763-a545b7fcccc5"


@pytest.mark.parametrize("key", [HEX, HEX + "9e2d7a1f", MIXED, UUID])
@pytest.mark.parametrize("url", [
    "https://bsc.blockpi.network/v1/rpc/{}",
    "https://eth-mainnet.g.alchemy.com/v2/{}",
    "wss://mainnet.infura.io/ws/v3/{}",
    "https://x.quiknode.pro/{}/",
    "https://rpc.ankr.com/eth/{}",
    "https://1rpc.io/{}/eth",
    "https://lb.drpc.org/ogrpc?network=ethereum&dkey={}",
    "HTTPS://Eth-Mainnet.Alchemy.com:443/v2/{}",
])
@pytest.mark.parametrize("around", ["{}", "BSC_RPC_URL={}", "see {}.", "({})", "[{}](x), y", '{{"url": "{}"}}',
                                    '"{{\\"url\\": \\"{}\\"}}"', "│ RPC │{}│"])
def test_the_key_of_an_rpc_url_is_masked(url, key, around):
    text = around.format(url.format(key))
    for out in (redact_sensitive_text(text, force=True), redact_sensitive_text(text, force=True, file_read=True),
                redact_terminal_output(text, "python app.py", force=True)):
        assert key not in out
        assert url.split("{")[0] in out
        head, tail = text.split(key)
        assert out.startswith(head) and out.endswith(tail)


@pytest.mark.parametrize("text", [
    f"https://github.com/o/r/commit/{HEX}9e2d7a1f",
    f"https://alchemy.com.example.org/v2/{HEX}",
    f"https://alchemy.community/v2/{HEX}",
    "https://www.alchemy.com/docs/reference/eth-getlogs-and-eth-getblockbynumber-2",
    f"https://docs.infura.io/{MIXED}",
    "https://alchemy.com/blog/how-to-build-a-web3-app-in-2026-with-erc-4337",
    "https://dashboard.tenderly.co/tx/mainnet/0x" + HEX * 2,
    "https://eth-mainnet.g.alchemy.com/v2/${ALCHEMY_KEY}",
    "https://eth-mainnet.g.alchemy.com/v2/YOUR_API_KEY",
    "https://ipfs.infura.io/ipfs/QmYwAPJzv5CZsnA625s3Xf2nemtYgPpHdWEz79ojWWnTxP",
    "https://rpc.ankr.com/eth",
    f"https://rpc.ankr.com/eth,https://github.com/o/r/commit/{HEX}9e2d7a1f",
    f"[https://rpc.ankr.com/eth](https://github.com/o/r/commit/{HEX}9e2d7a1f)",
])
def test_other_urls_stay(text):
    assert redact_sensitive_text(text, force=True) == text


@pytest.mark.parametrize("line", ["DEPLOYER_PK={}", "export PK={}", "PK: '{}'", '"BOT_PK": "{}"'])
def test_a_wallet_key_is_masked(line):
    key = "0x" + HEX + HEX.upper()
    assert key not in redact_sensitive_text(line.format(key), force=True)
    assert key not in redact_terminal_output(line.format(key), "cat hardhat.config.js", force=True)


@pytest.mark.parametrize("text", ["https://mainnet.infura.io/v3/{}", "https://lb.drpc.org/ogrpc?dkey={}", "BOT_PK=0x{0}{0}"])
def test_a_file_read_gets_the_mask_that_cannot_be_written_back(text):
    out = redact_sensitive_text(text.format(HEX), force=True, file_read=True)
    assert out == text.split("{")[0].removesuffix("0x") + "«redacted-secret»"


@pytest.mark.parametrize("line", ["USER_PK=12", "TX_HASH=0x" + HEX * 2, "PKG=0x" + HEX * 2, "APK=0x" + HEX * 2, "PK=0x" + HEX])
def test_other_values_stay(line):
    assert redact_sensitive_text(line, force=True, code_file=True) == line
