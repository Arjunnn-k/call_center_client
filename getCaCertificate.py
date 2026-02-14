import ssl
import os
import certifi

def is_ca_certificate_present():
    # Check if default CA file exists
    default_ca = ssl.get_default_verify_paths().cafile
    if default_ca and os.path.exists(default_ca):
        return True, default_ca
    
    # Check if certifi CA file exists
    certifi_ca = certifi.where()
    if certifi_ca and os.path.exists(certifi_ca):
        return True, certifi_ca

    return False, None


# Example usage:
exists, path = is_ca_certificate_present()
if exists:
    print(f"CA certificate found at: {path}")
else:
    print("No CA certificate found.")
