//! Validation and denylisting for child-process environment entries.

/// Environment keys that can alter executable lookup, startup hooks, interpreter
/// behavior, credentials, or host tooling. Matching is ASCII case-insensitive.
const DANGEROUS_ENV_KEYS: &[&str] = &[
    "PATH",
    "SUDO_ASKPASS",
    "IFS",
    "ENV",
    "BASH_ENV",
    "CDPATH",
    "GLOBIGNORE",
    "PROMPT_COMMAND",
    "SHELLOPTS",
    "BASHOPTS",
    "PS4",
    "FPATH",
    "ZDOTDIR",
    "HOME",
    "SHELL",
    "USER",
    "LOGNAME",
    "TMPDIR",
    "RIPGREP_CONFIG_PATH",
    "GOFLAGS",
    "GOENV",
    "GOPATH",
    "GOROOT",
    "GOCACHE",
    "GOMODCACHE",
    "CC",
    "CXX",
    "RUSTFLAGS",
    "RUSTDOCFLAGS",
    "JAVA_TOOL_OPTIONS",
    "JDK_JAVA_OPTIONS",
    "_JAVA_OPTIONS",
    "CLASSPATH",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "SSLKEYLOGFILE",
    "CURL_CA_BUNDLE",
    "REQUESTS_CA_BUNDLE",
    "NODE_EXTRA_CA_CERTS",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "GCONV_PATH",
    "GLIBC_TUNABLES",
    "LOCPATH",
    "HOSTALIASES",
    "RESOLV_HOST_CONF",
    "RES_OPTIONS",
    "NLSPATH",
    "LOCALDOMAIN",
    "GETCONF_DIR",
    "PAGER",
    "MANPAGER",
    "EDITOR",
    "VISUAL",
    "LESSOPEN",
    "LESSCLOSE",
    "LESS",
    "BROWSER",
    "KUBECONFIG",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "XDG_CONFIG_HOME",
    "XDG_CONFIG_DIRS",
    "XDG_DATA_HOME",
    "XDG_DATA_DIRS",
    "XDG_CACHE_HOME",
    "MAVEN_OPTS",
    "GRADLE_OPTS",
    "MAKEFLAGS",
    "MFLAGS",
    "AWKPATH",
    "DOTNET_STARTUP_HOOKS",
    "VIRTUAL_ENV",
    "TMP",
    "TEMP",
    "TZDIR",
];

/// Dangerous environment-key prefixes, expressed in ASCII uppercase.
const DANGEROUS_ENV_PREFIXES: &[&str] = &[
    "LD_",
    "DYLD_",
    "BASH_FUNC_",
    "GIT_",
    "CGO_",
    "CARGO_",
    "RUSTC",
    "RUSTUP_",
    "PYTHON",
    "PIP_",
    "UV_",
    "NODE_",
    "NPM_",
    "YARN_",
    "PNPM_",
    "DENO_",
    "BUN_",
    "PERL",
    "RUBY",
    "GEM_",
    "BUNDLE_",
    "OPENSSL_",
    "DOCKER_",
    "SSH_",
    "AWS_",
    "GCP_",
    "AZURE_",
    "CONDA_",
    "LUA_",
    "PHP_",
    "DOTNET_",
    "COMPLUS_",
    "CORECLR_",
    "HERMES_",
];

/// Return whether an environment key can influence command execution or expose
/// host configuration. Comparisons use ASCII uppercase and ignore letter case.
#[must_use]
pub fn is_dangerous_env_key(key: &str) -> bool {
    let normalized = key.to_ascii_uppercase();
    DANGEROUS_ENV_KEYS.contains(&normalized.as_str())
        || DANGEROUS_ENV_PREFIXES
            .iter()
            .any(|prefix| normalized.starts_with(prefix))
}

/// Validate an environment key without normalizing or removing any characters.
///
/// Empty keys, `=`, NUL, control characters, and whitespace are invalid.
pub fn validate_env_key(key: &str) -> Result<(), String> {
    if key.is_empty() {
        return Err("environment variable key must not be empty".to_owned());
    }
    if key.contains('\0') {
        return Err("environment variable key contains a NUL byte".to_owned());
    }
    if key.contains('=') {
        return Err(format!("environment variable key '{key}' contains '='"));
    }
    if key.chars().any(char::is_control) {
        let escaped = key.escape_default();
        return Err(format!(
            "environment variable key '{escaped}' contains a control character"
        ));
    }
    if key.chars().any(char::is_whitespace) {
        return Err(format!(
            "environment variable key '{key}' contains whitespace"
        ));
    }
    Ok(())
}

/// Validate one environment entry without silently changing its key or value.
pub fn validate_env_entry(key: &str, value: &str) -> Result<(), String> {
    validate_env_key(key)?;
    if value.contains('\0') {
        return Err(format!(
            "environment variable '{key}' has a value containing a NUL byte"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn additional_dangerous_environment_keys_and_prefixes_are_rejected() {
        for key in [
            "SSLKEYLOGFILE",
            "GLIBC_TUNABLES",
            "TZDIR",
            "XDG_CONFIG_DIRS",
            "XDG_DATA_DIRS",
            "MAVEN_OPTS",
            "GRADLE_OPTS",
            "PIP_INDEX_URL",
            "UV_INDEX_URL",
            "YARN_REGISTRY",
            "PNPM_HOME",
            "RUSTUP_TOOLCHAIN",
        ] {
            assert!(
                super::is_dangerous_env_key(key),
                "environment key was accepted: {key}"
            );
        }
    }
}
