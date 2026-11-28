package org.isa.isa_agent;

import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.util.Log;

/**
 * ISA 2.7.1 (APK): start the unattended foreground service after the device boots and the user
 * unlocks it once (BOOT_COMPLETED is delivered only after the first unlock: app data is
 * credential-encrypted). Only the system can send BOOT_COMPLETED (protected broadcast); any other
 * action is ignored. The service decides itself whether to run jobs (charging, HOLD, AUTO).
 * Same intent as the UI's ServiceIsaworker.start(), but via startForegroundService: a background
 * start of a plain service is refused on API 26+, and PythonService.onStartCommand calls
 * startForeground at once (serviceStartAsForeground=true), inside the FGS start window that the
 * BOOT_COMPLETED exemption allows.
 */
public class BootReceiver extends BroadcastReceiver {
    private static final String TAG = "isa-boot";

    @Override
    public void onReceive(Context context, Intent intent) {
        if (intent == null || !Intent.ACTION_BOOT_COMPLETED.equals(intent.getAction())) {
            return;
        }
        try {
            Intent svc = ServiceIsaworker.getDefaultIntent(context, "", "ISA Agent", "Isaworker", "boot");
            context.startForegroundService(svc);
            Log.i(TAG, "service start requested after boot");
        } catch (Exception e) {
            Log.e(TAG, "service start after boot failed: " + e);
        }
    }
}
