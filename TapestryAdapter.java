import java.lang.reflect.Field;
import java.lang.reflect.Proxy;
import java.util.Arrays;
import java.util.Set;

import ow.id.ID;
import ow.id.IDAddressPair;
import ow.messaging.emulator.EmuMessagingProvider;
import ow.routing.RoutingAlgorithm;
import ow.routing.RoutingRuntime;
import ow.routing.RoutingService;
import ow.routing.plaxton.Plaxton;
import ow.routing.plaxton.PlaxtonConfiguration;
import ow.routing.plaxton.RoutingTable;
import ow.routing.tapestry.TapestryProvider;

public final class TapestryAdapter {
    private final RoutingAlgorithm[] algorithms;
    private final RoutingTable[] tables;
    private final IDAddressPair[] peers;
    private final ID[] keys;

    public TapestryAdapter(String[] nodeIDs, String[] keyIDs) throws Exception {
        int size = nodeIDs.length;
        algorithms = new RoutingAlgorithm[size];
        tables = new RoutingTable[size];
        peers = new IDAddressPair[size];
        keys = Arrays.stream(keyIDs).map(id -> ID.parseID("id:" + id, 20)).toArray(ID[]::new);
        EmuMessagingProvider addresses = new EmuMessagingProvider();
        TapestryProvider provider = new TapestryProvider();
        PlaxtonConfiguration config = (PlaxtonConfiguration) provider.getDefaultConfiguration();
        config.setReplaceProbability(0);
        config.setUseTimerInsteadOfThread(false);
        Field table = Plaxton.class.getDeclaredField("routingTable");
        table.setAccessible(true);

        for (int i = 0; i < size; i++) {
            IDAddressPair self = IDAddressPair.getIDAddressPair(ID.parseID("id:" + nodeIDs[i], 20),
                addresses.getMessagingAddress("emu" + i, i + 1));
            peers[i] = self;
            RoutingService service = (RoutingService) Proxy.newProxyInstance(
                RoutingService.class.getClassLoader(),
                new Class<?>[] { RoutingService.class, RoutingRuntime.class },
                (proxy, method, args) -> {
                    switch (method.getName()) {
                        case "getSelfIDAddressPair": return self;
                        case "getMessageSender":
                        case "addMessageHandler": return null;
                        default: throw new UnsupportedOperationException(method.getName());
                    }
                });
            algorithms[i] = provider.initializeAlgorithmInstance(config, service);
            tables[i] = (RoutingTable) table.get(algorithms[i]);
        }
    }

    public void learn(int node, int[] contacts) {
        for (int contact : contacts) {
            algorithms[node].touch(peers[contact]);
        }
    }

    public void forget(int node, int contact) {
        algorithms[node].forget(peers[contact]);
    }

    public int[] candidates(int node, int key, int limit) {
        return Arrays.stream(algorithms[node].nextHopCandidates(keys[key], null, false, limit, null))
            .mapToInt(peer -> peer.getPort() - 1).toArray();
    }

    public int[] entries(int node) {
        return known(node).stream().mapToInt(peer -> peer.getPort() - 1)
            .filter(peer -> peer != node).sorted().toArray();
    }

    private Set<IDAddressPair> known(int node) {
        return tables[node].getNodes(0, 40);
    }

    public int[] sizes() {
        int[] counts = new int[peers.length];
        for (int node = 0; node < peers.length; node++) {
            Set<IDAddressPair> contacts = known(node);
            counts[node] = contacts.size() - (contacts.contains(peers[node]) ? 1 : 0);
        }
        return counts;
    }

    public int root(int node, int key) {
        for (int hop = 0; hop <= peers.length; hop++) {
            int next = candidates(node, key, 1)[0];
            if (next == node) return node;
            node = next;
        }
        throw new IllegalStateException("Surrogate route did not converge for key " + key);
    }
}
