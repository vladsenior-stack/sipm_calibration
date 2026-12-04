import os
import owncloud
import netrc


def sync_backup(local_path, cloud_path):
    ## Each user needs to set up their own credentials file.
    ## touch ~/.netrc

    credentials = netrc.netrc().authenticators("syncandshare.desy.de")

    if credentials is None:
        raise RuntimeError("Missing Sync & Share credentials in ~/.netrc")

    username, _, password = credentials

    webdav_url = "https://syncandshare.desy.de/"

    oc = owncloud.Client(webdav_url)

    # Log in
    try:
        oc.login(username, password)
        print("✅ Login successful!")
    except owncloud.HTTPResponseError as e:
        print(f"❌ HTTP Error {e.status_code}: {e}")
        return False
    except Exception as ex:
        print(f"❌ Other Error: {ex}")
        return False

    try:
        # Create the remote folder if needed
        try:
            oc.mkdir(cloud_path)
            print(f"📁 Created remote folder: {cloud_path}")
        except owncloud.HTTPResponseError as e:
            if e.status_code != 405:  # 405: folder already exists
                raise

        # Upload the single configuration file
        remote_file = cloud_path.rstrip("/") + "/" + os.path.basename(local_path)

        if oc.put_file(remote_file, local_path):
            print(f"✅ Uploaded: {local_path}")
            return True
        else:
            print(f"❌ Failed to upload: {local_path}")
            return False

    except owncloud.HTTPResponseError as e:
        print(f"❌ HTTP Error {e.status_code}: {e}")
        return False
    except Exception as ex:
        print(f"❌ Other Error: {ex}")
        return False
    finally:
        oc.logout()
