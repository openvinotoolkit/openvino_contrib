// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

package com.openvino.notes.identity.google

import android.app.Activity
import androidx.credentials.CredentialManager
import androidx.credentials.CustomCredential
import androidx.credentials.GetCredentialRequest
import androidx.credentials.exceptions.GetCredentialCancellationException
import androidx.credentials.exceptions.GetCredentialException
import com.google.android.libraries.identity.googleid.GetGoogleIdOption
import com.google.android.libraries.identity.googleid.GoogleIdTokenCredential
import com.google.android.libraries.identity.googleid.GoogleIdTokenParsingException
import com.openvino.notes.identity.api.AuthenticationState
import com.openvino.notes.identity.api.DriveAuthorizationState
import com.openvino.notes.identity.api.IdentityOutcome
import com.openvino.notes.identity.api.IdentityService
import com.openvino.notes.identity.api.UserSession
import com.openvino.notes.identity.api.port.AccessTokenOutcome
import com.openvino.notes.identity.api.port.AccessTokenProvider
import com.openvino.notes.kernel.AccountKey
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import java.util.concurrent.atomic.AtomicLong

sealed interface GoogleSignInResult {
    data class Authenticated(
        val session: UserSession,
    ) : GoogleSignInResult

    data object Cancelled : GoogleSignInResult

    data class NotConfigured(
        val reason: String,
    ) : GoogleSignInResult

    data class Failed(
        val code: String,
    ) : GoogleSignInResult
}

sealed interface GoogleDriveAuthorizationResult {
    data object Authorized : GoogleDriveAuthorizationResult

    data object Cancelled : GoogleDriveAuthorizationResult

    data class NotConfigured(
        val reason: String,
    ) : GoogleDriveAuthorizationResult

    data class Failed(
        val code: String,
    ) : GoogleDriveAuthorizationResult
}

/** Activity-scoped launcher boundary implemented by the app once Google Identity is configured. */
interface GoogleIdentityLauncher {
    suspend fun launchSignIn(): GoogleSignInResult

    suspend fun authorizeDrive(): GoogleDriveAuthorizationResult
}

data class GoogleIdentityConfig(
    val clientId: String?,
    val isReady: Boolean,
) {
    internal val sdkClientId: String?
        get() = if (isReady) clientId?.trim()?.takeIf(String::isNotEmpty) else null
}

private class UnconfiguredGoogleIdentityLauncher(
    private val signInReason: String = "Google Identity client is not configured",
    private val driveAuthorizationReason: String = "Drive OAuth scope is not configured",
) : GoogleIdentityLauncher {
    override suspend fun launchSignIn() =
        GoogleSignInResult.NotConfigured(
            signInReason,
        )

    override suspend fun authorizeDrive() =
        GoogleDriveAuthorizationResult.NotConfigured(
            driveAuthorizationReason,
        )
}

private class CredentialManagerGoogleIdentityLauncher(
    private val activity: Activity,
    private val clientId: String,
) : GoogleIdentityLauncher {
    private val credentialManager by lazy { CredentialManager.create(activity) }

    override suspend fun launchSignIn(): GoogleSignInResult {
        val googleIdOption =
            GetGoogleIdOption
                .Builder()
                .setServerClientId(clientId)
                .setFilterByAuthorizedAccounts(false)
                .setAutoSelectEnabled(false)
                .build()
        val request =
            GetCredentialRequest
                .Builder()
                .addCredentialOption(googleIdOption)
                .build()

        val credential =
            try {
                credentialManager.getCredential(activity, request).credential
            } catch (_: GetCredentialCancellationException) {
                return GoogleSignInResult.Cancelled
            } catch (_: GetCredentialException) {
                return GoogleSignInResult.Failed("google.credential_request_failed")
            }

        if (credential !is CustomCredential ||
            credential.type != GoogleIdTokenCredential.TYPE_GOOGLE_ID_TOKEN_CREDENTIAL
        ) {
            return GoogleSignInResult.Failed("google.unexpected_credential_type")
        }

        return try {
            GoogleIdTokenCredential.createFrom(credential.data)
            GoogleSignInResult.Failed("google.account_resolution_not_connected")
        } catch (_: GoogleIdTokenParsingException) {
            GoogleSignInResult.Failed("google.invalid_credential")
        }
    }

    override suspend fun authorizeDrive() = GoogleDriveAuthorizationResult.NotConfigured("Drive Activity Result flow is not connected")
}

internal data class OperationContext(
    val generation: Long,
    val accountKey: AccountKey?,
)

internal class GoogleIdentityService :
    IdentityService,
    AccessTokenProvider {
    private val authentication = MutableStateFlow<AuthenticationState>(AuthenticationState.Initializing)
    private val driveAuthorization = MutableStateFlow(DriveAuthorizationState.NOT_AUTHORIZED)
    private val cachedTokens = mutableMapOf<AccountKey, String>()

    private val sessionGeneration = AtomicLong(0L)

    override val authenticationState: StateFlow<AuthenticationState> = authentication
    override val driveAuthorizationState: StateFlow<DriveAuthorizationState> = driveAuthorization

    override fun currentAccountKey() = (authentication.value as? AuthenticationState.SignedIn)?.session?.accountKey

    fun captureContext(): OperationContext =
        OperationContext(
            generation = sessionGeneration.get(),
            accountKey = currentAccountKey(),
        )

    fun completeInitialization(session: UserSession?) {
        sessionGeneration.incrementAndGet()
        authentication.value = session?.let(AuthenticationState::SignedIn) ?: AuthenticationState.SignedOut
    }

    fun accept(
        result: GoogleSignInResult,
        context: OperationContext,
    ): IdentityOutcome {
        // Discard if the session generation has changed (e.g., a logout occurred)
        if (context.generation != sessionGeneration.get()) {
            return IdentityOutcome.Failed("identity.stale_operation")
        }

        return when (result) {
            is GoogleSignInResult.Authenticated -> {
                val accountChanged = currentAccountKey() != result.session.accountKey
                authentication.value = AuthenticationState.SignedIn(result.session)

                sessionGeneration.incrementAndGet()

                if (accountChanged) {
                    driveAuthorization.value = DriveAuthorizationState.NOT_AUTHORIZED
                }
                IdentityOutcome.Completed
            }

            GoogleSignInResult.Cancelled -> {
                IdentityOutcome.Cancelled
            }

            is GoogleSignInResult.NotConfigured -> {
                IdentityOutcome.NotConfigured(result.reason)
            }

            is GoogleSignInResult.Failed -> {
                IdentityOutcome.Failed(result.code)
            }
        }
    }

    fun accept(
        result: GoogleDriveAuthorizationResult,
        context: OperationContext,
    ): IdentityOutcome {
        if (context.generation != sessionGeneration.get() ||
            context.accountKey == null ||
            context.accountKey != currentAccountKey()
        ) {
            return IdentityOutcome.Failed("identity.stale_operation")
        }

        return when (result) {
            GoogleDriveAuthorizationResult.Authorized -> {
                driveAuthorization.value = DriveAuthorizationState.AUTHORIZED
                IdentityOutcome.Completed
            }

            GoogleDriveAuthorizationResult.Cancelled -> {
                IdentityOutcome.Cancelled
            }

            is GoogleDriveAuthorizationResult.NotConfigured -> {
                IdentityOutcome.NotConfigured(result.reason)
            }

            is GoogleDriveAuthorizationResult.Failed -> {
                IdentityOutcome.Failed(result.code)
            }
        }
    }

    override suspend fun signOut(): IdentityOutcome {
        sessionGeneration.incrementAndGet() // Invalidate current operations
        currentAccountKey()?.let { invalidateAccessToken(it) }
        authentication.value = AuthenticationState.SignedOut
        driveAuthorization.value = DriveAuthorizationState.NOT_AUTHORIZED
        return IdentityOutcome.Completed
    }

    override suspend fun disconnect(): IdentityOutcome = signOut()

    override suspend fun accessToken(accountKey: AccountKey): AccessTokenOutcome =
        when {
            currentAccountKey() == null -> AccessTokenOutcome.SignedOut
            currentAccountKey() != accountKey -> AccessTokenOutcome.Failed("identity.account_mismatch")
            driveAuthorization.value != DriveAuthorizationState.AUTHORIZED -> AccessTokenOutcome.NotAuthorized
            else -> AccessTokenOutcome.Failed("google.token_provider_not_connected")
        }

    override suspend fun invalidateAccessToken(accountKey: AccountKey) {
        cachedTokens.remove(accountKey)
    }
}

class GoogleIdentityUiController internal constructor(
    private val service: GoogleIdentityService,
    private val launcher: GoogleIdentityLauncher,
) {
    suspend fun signIn(): IdentityOutcome {
        val context = service.captureContext()
        return service.accept(launcher.launchSignIn(), context)
    }

    suspend fun authorizeDrive(): IdentityOutcome {
        val context = service.captureContext()
        return service.accept(launcher.authorizeDrive(), context)
    }
}

class GoogleIdentityComponent private constructor(
    private val service: GoogleIdentityService,
    private val config: GoogleIdentityConfig,
) {
    val identityService: IdentityService = service
    val accessTokenProvider: AccessTokenProvider = service

    /** Creates Activity-owned Google API state without retaining the Activity in this component. */
    fun createActivityController(activity: Activity): GoogleIdentityUiController =
        GoogleIdentityUiController(service, createLauncher(activity, config))

    internal fun createActivityController(launcher: GoogleIdentityLauncher): GoogleIdentityUiController =
        GoogleIdentityUiController(service, launcher)

    companion object {
        fun create(config: GoogleIdentityConfig = GoogleIdentityConfig(clientId = null, isReady = false)): GoogleIdentityComponent {
            val service = GoogleIdentityService()
            // Session persistence is not connected yet; keep the startup transition explicit.
            service.completeInitialization(null)
            return GoogleIdentityComponent(service, config)
        }

        private fun createLauncher(
            activity: Activity,
            config: GoogleIdentityConfig,
        ): GoogleIdentityLauncher {
            val clientId = config.sdkClientId ?: return UnconfiguredGoogleIdentityLauncher()
            return CredentialManagerGoogleIdentityLauncher(activity, clientId)
        }
    }
}
