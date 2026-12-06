# Paper-only execution

DSRL is a local simulator. **Never send an order or order-management request from DSRL to a production exchange or any service that can route it there.** This rule applies to every command, model, experiment, demo, and test.

## Allowed exchange traffic

Use public, read-only endpoints for market data and instrument metadata. A public production market-data connection may receive books and trades. Keep order creation, fills, cash, positions, and P&L inside the local simulator.

## Rules for changes and tests

- Never call exchange order-entry, amendment, cancellation, batch-order, or other private trading endpoints. This includes indirect routing through brokers, gateways, webhooks, or third-party clients.
- Never load trading credentials or add a command, flag, configuration setting, or fallback that enables live order routing. If a requested change requires live routing, stop and flag it as outside DSRL's scope.
- Treat generated order records as simulation data. Keep the order and fill path free of exchange clients and outbound requests.
- Use recorded data, synthetic fixtures, or mocked transports to test order and fill behavior. For changes to exchange connectivity, verify that outbound calls are limited to the public read-only data operations the feature needs.
