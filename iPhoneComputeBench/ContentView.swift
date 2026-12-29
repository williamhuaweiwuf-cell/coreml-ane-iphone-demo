import SwiftUI

struct ContentView: View {
    var body: some View {
        TabView {
            QwenChatBenchView()
                .tabItem {
                    Label("千问 0.6B", systemImage: "bubble.left.and.text.bubble.right")
                }

            CoreMLBenchView()
                .tabItem {
                    Label("Core ML 卷积", systemImage: "cpu")
                }

            MetalBenchView()
                .tabItem {
                    Label("Metal 实锤", systemImage: "flame")
                }
        }
    }
}
